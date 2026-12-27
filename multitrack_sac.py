"""Train one SAC policy on multiple courses with balanced replay."""
from __future__ import annotations

import argparse
import collections
import dataclasses
import gc
import hashlib
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import lz4.frame

from mk64_env.preview import LivePreview
from mk64_env.wrappers import make_pixel_env
from train_sac import Config, SAC

TRAIN_COURSES = ("LuigiRaceway", "MooMooFarm", "KoopaTroopaBeach", "ChocoMountain")
HELD_OUT = ("MarioRaceway", "KalimariDesert")


def resident_memory_mib():
    """Return process resident memory on Linux, or None when unavailable."""
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) / 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


class ProgressStall:
    """Stop an evaluation after a window with almost no net forward progress."""

    def __init__(self, window=180, minimum_progress=0.001):
        if window < 1 or minimum_progress < 0:
            raise ValueError("invalid stall detection settings")
        self.window = window
        self.minimum_progress = minimum_progress
        self.history = collections.deque(maxlen=window + 1)

    def observe(self, progress):
        self.history.append(float(progress))
        return len(self.history) == self.window + 1 and self.history[-1] - self.history[0] <= self.minimum_progress


def evaluate_single_policy(agent, config, max_steps, should_stop, stall_window=180, minimum_progress=0.001):
    """Evaluate one deterministic race, stopping on prolonged lack of progress."""
    env = make_pixel_env(config.course, config.frame_skip, 128, config.stack_frames, max_steps=max_steps)
    try:
        obs, info = env.reset()
        stall = ProgressStall(stall_window, minimum_progress)
        stall.observe(info["progress"])
        total = 0.0
        for step in range(1, max_steps + 1):
            if should_stop(): return None
            state = torch.from_numpy(np.asarray(obs)).unsqueeze(0).float().div(255).to(agent.device)
            with torch.no_grad():
                mean, _, logits = agent.actor.actor_net(state)
                action = torch.cat([torch.tanh(mean) * 80.0, (logits >= 0).float()], dim=-1)
            obs, reward, terminated, truncated, info = env.step(action.cpu().numpy().flatten())
            total += reward
            stalled = stall.observe(info["progress"])
            if terminated or truncated or stalled:
                reason = "finished" if terminated else "step_limit" if truncated else "stalled"
                return float(info["progress"]), total, bool(terminated), step, reason
        raise RuntimeError("evaluation did not terminate at its step limit")
    finally:
        env.close()


class BalancedReplay:
    """Bounded, per-course replay with equal sampling among populated courses."""

    def __init__(self, courses, capacity):
        if capacity < len(courses) or capacity % len(courses):
            raise ValueError("replay capacity must be divisible by the number of courses")
        self.courses = tuple(courses)
        self.capacity = capacity
        self.buckets = {c: collections.deque(maxlen=capacity // len(courses)) for c in courses}
        self.frame_store = {}
        self.frame_refs = collections.Counter()

    def __len__(self):
        return sum(map(len, self.buckets.values()))

    def push(self, course, obs, action, reward, next_obs, done):
        def pack(frame):
            frame = np.asarray(frame)
            if frame.dtype != np.uint8:
                raise ValueError("replay observations must be uint8")
            if frame.ndim < 1: raise ValueError("replay observations must have a frame axis")
            keys = []
            for part in frame:
                part = np.asarray(part)
                raw = part.tobytes(order='C')
                shape = tuple(part.shape)
                key = hashlib.blake2b(repr(shape).encode() + raw, digest_size=16).digest()
                if key in self.frame_store:
                    old_shape, data = self.frame_store[key]
                    if old_shape != shape or lz4.frame.decompress(data) != raw:
                        raise ValueError("replay frame hash collision")
                else:
                    self.frame_store[key] = (shape, lz4.frame.compress(raw, compression_level=0))
                self.frame_refs[key] += 1
                keys.append(key)
            return (tuple(frame.shape), tuple(keys))
        transition = (pack(obs), action, reward, pack(next_obs), done)
        bucket = self.buckets[course]
        if len(bucket) == bucket.maxlen:
            old = bucket.popleft()
            for key in (*old[0][1], *old[3][1]):
                self.frame_refs[key] -= 1
                if self.frame_refs[key] == 0:
                    del self.frame_refs[key]
                    del self.frame_store[key]
        bucket.append(transition)

    def sample(self, batch_size, device):
        active = [c for c in self.courses if self.buckets[c]]
        if not active:
            raise ValueError("cannot sample an empty replay buffer")
        counts = {c: batch_size // len(active) for c in active}
        for c in random.sample(active, batch_size % len(active)):
            counts[c] += 1
        return self.sample_counts(counts, device)

    def sample_counts(self, counts, device):
        """Sample specified per-course counts, with replacement if needed."""
        if any(c not in self.buckets or n < 0 for c, n in counts.items()):
            raise ValueError("invalid replay sample counts")
        active = [c for c, n in counts.items() if n]
        if not active or any(not self.buckets[c] for c in active):
            raise ValueError("cannot sample an empty replay bucket")
        batch = []
        for course in active:
            pool = self.buckets[course]
            n = counts[course]
            batch.extend(random.sample(pool, n) if len(pool) >= n else random.choices(pool, k=n))
        random.shuffle(batch)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        frame_cache = {}
        def frames(packed):
            observations = []
            for obs_shape, keys in packed:
                parts = []
                for key in keys:
                    if key not in frame_cache:
                        shape, data = self.frame_store[key]
                        frame_cache[key] = np.frombuffer(lz4.frame.decompress(data), dtype=np.uint8).reshape(shape)
                    parts.append(frame_cache[key])
                observations.append(np.stack(parts).reshape(obs_shape))
            return torch.from_numpy(np.stack(observations)).to(device).float().div_(255)
        return (frames(obs), torch.from_numpy(np.stack(actions)).float().to(device),
                torch.tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1),
                frames(next_obs), torch.tensor(dones, dtype=torch.float32, device=device).unsqueeze(1))


class ProtectedReplay:
    """Preserve teacher data while balancing teacher/online samples by course."""

    def __init__(self, courses, online_capacity, expert_capacity):
        self.courses = tuple(courses)
        self.online = BalancedReplay(courses, online_capacity)
        self.expert = BalancedReplay(courses, expert_capacity)
        # Existing training code pushes and reports the online buckets.
        self.buckets = self.online.buckets

    def __len__(self):
        return len(self.online) + len(self.expert)

    def push(self, course, obs, action, reward, next_obs, done):
        self.online.push(course, obs, action, reward, next_obs, done)

    def sample(self, batch_size, device):
        if batch_size < 1 or any(not self.expert.buckets[c] for c in self.courses):
            raise ValueError("protected replay requires expert data for every course")
        counts = {c: batch_size // len(self.courses) for c in self.courses}
        for c in random.sample(self.courses, batch_size % len(self.courses)):
            counts[c] += 1
        expert_counts, online_counts = {}, {}
        for course, count in counts.items():
            # If a course has no student data yet, fill its share from experts.
            online_counts[course] = count // 2 if self.online.buckets[course] else 0
            expert_counts[course] = count - online_counts[course]
        batches = []
        if sum(expert_counts.values()):
            batches.append(self.expert.sample_counts(expert_counts, device))
        if sum(online_counts.values()):
            batches.append(self.online.sample_counts(online_counts, device))
        combined = tuple(torch.cat(items, dim=0) for items in zip(*batches))
        indices = list(range(batch_size))
        random.shuffle(indices)
        order = torch.tensor(indices, device=device)
        return tuple(item.index_select(0, order) for item in combined)


def save_checkpoint(path, agent, replay, episode, step, best_progress, block_episodes):
    online = replay.online if isinstance(replay, ProtectedReplay) else replay
    state = {"format": "mk64-multitrack-v3", "replay_encoding": "shared_lz4_frames_v1", "config": dataclasses.asdict(agent.config),
             "train_courses": TRAIN_COURSES, "held_out": HELD_OUT,
             "episode": episode, "step": step, "best_progress": best_progress, "block_episodes": block_episodes,
             "actor": agent.actor.actor_net.state_dict(), "critic": agent.critic.critic_net.state_dict(),
             "target": agent.critic.target_net.state_dict(), "actor_optimizer": agent.actor.optimizer.state_dict(),
             "critic_optimizer": agent.critic.optimizer.state_dict(), "log_alpha": agent.entropy.log_alpha.detach(),
             "entropy_optimizer": agent.entropy.optimizer.state_dict(),
             "replay_by_course": {c: list(online.buckets[c]) for c in TRAIN_COURSES},
             "replay_frame_store": online.frame_store,
             "random_state": random.getstate(), "numpy_state": np.random.get_state(),
             "torch_state": torch.get_rng_state(),
             "cuda_state": torch.cuda.get_rng_state_all() if agent.device.type == "cuda" else None}
    if isinstance(replay, ProtectedReplay):
        state.update({"format": "mk64-multitrack-v4",
                      "expert_capacity": replay.expert.capacity,
                      "expert_replay_by_course": {c: list(replay.expert.buckets[c]) for c in TRAIN_COURSES},
                      "expert_replay_frame_store": replay.expert.frame_store})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def restore_checkpoint(state, agent, replay):
    if state.get("format") not in ("mk64-multitrack-v1", "mk64-multitrack-v2", "mk64-multitrack-v3", "mk64-multitrack-v4") or tuple(state["train_courses"]) != TRAIN_COURSES or tuple(state["held_out"]) != HELD_OUT:
        raise ValueError("incompatible multi-track checkpoint")
    if state["format"] == "mk64-multitrack-v4":
        if state.get("replay_encoding") != "shared_lz4_frames_v1":
            raise ValueError("unknown replay encoding")
        if not isinstance(replay, ProtectedReplay) or state["expert_capacity"] != replay.expert.capacity:
            raise ValueError("protected replay configuration differs from checkpoint")
        for dest, prefix in ((replay.online, "replay"), (replay.expert, "expert_replay")):
            buckets, frames = state[prefix + "_by_course"], state[prefix + "_frame_store"]
            if set(buckets) != set(TRAIN_COURSES):
                raise ValueError("checkpoint has incompatible replay buckets")
            dest.frame_store = dict(frames)
            for course in TRAIN_COURSES:
                if len(buckets[course]) > dest.buckets[course].maxlen:
                    raise ValueError("replay capacity is smaller than checkpoint")
                dest.buckets[course].extend(buckets[course])
                for transition in dest.buckets[course]:
                    dest.frame_refs.update((*transition[0][1], *transition[3][1]))
            if set(dest.frame_refs) != set(dest.frame_store):
                raise ValueError("replay frame store is inconsistent")
        if any(not replay.expert.buckets[c] for c in TRAIN_COURSES):
            raise ValueError("protected checkpoint is missing expert data")
        # Restore the networks and RNG through the existing v3 logic without
        # touching either of the protected replay buffers a second time.
        model_state = dict(state)
        model_state.update({"format": "mk64-multitrack-v3", "replay_by_course": {c: [] for c in TRAIN_COURSES}, "replay_frame_store": {}})
        restore_checkpoint(model_state, agent, BalancedReplay(TRAIN_COURSES, len(TRAIN_COURSES)))
        return
    if state["format"] == "mk64-multitrack-v2" and state.get("replay_encoding") != "lz4_uint8_v1":
        raise ValueError("unknown replay encoding")
    if state["format"] == "mk64-multitrack-v3":
        if state.get("replay_encoding") != "shared_lz4_frames_v1": raise ValueError("unknown replay encoding")
        replay.frame_store = dict(state["replay_frame_store"])
    if set(state["replay_by_course"]) != set(TRAIN_COURSES):
        raise ValueError("checkpoint has incompatible replay buckets")
    for c in TRAIN_COURSES:
        if len(state["replay_by_course"][c]) > replay.buckets[c].maxlen:
            raise ValueError("replay capacity is smaller than checkpoint")
        if state["format"] == "mk64-multitrack-v1":
            for transition in state["replay_by_course"][c]:
                replay.push(c, *transition)
        elif state["format"] == "mk64-multitrack-v2":
            for obs, action, reward, next_obs, done in state["replay_by_course"][c]:
                unpack = lambda packed: np.frombuffer(lz4.frame.decompress(packed[1]), dtype=np.uint8).reshape(packed[0])
                replay.push(c, unpack(obs), action, reward, unpack(next_obs), done)
        else:
            replay.buckets[c].extend(state["replay_by_course"][c])
            for transition in replay.buckets[c]:
                replay.frame_refs.update((*transition[0][1], *transition[3][1]))
    if state["format"] == "mk64-multitrack-v3" and set(replay.frame_refs) != set(replay.frame_store):
        raise ValueError("replay frame store is inconsistent")
    agent.actor.actor_net.load_state_dict(state["actor"])
    agent.critic.critic_net.load_state_dict(state["critic"])
    agent.critic.target_net.load_state_dict(state["target"])
    agent.actor.optimizer.load_state_dict(state["actor_optimizer"])
    agent.critic.optimizer.load_state_dict(state["critic_optimizer"])
    with torch.no_grad(): agent.entropy.log_alpha.copy_(state["log_alpha"])
    agent.entropy.optimizer.load_state_dict(state["entropy_optimizer"])
    agent.entropy.alpha = agent.entropy.log_alpha.exp()
    random.setstate(state["random_state"])
    np.random.set_state(state["numpy_state"])
    torch.set_rng_state(state["torch_state"])
    if agent.device.type == "cuda" and state["cuda_state"] is not None:
        torch.cuda.set_rng_state_all(state["cuda_state"])


def log_actor_health(agent, replay, step):
    """Log whether the actor responds to observations without changing replay RNG."""
    if not len(replay): return
    rng_state = random.getstate()
    try:
        states, _, _, _, _ = replay.sample(32, agent.device)
        with torch.no_grad():
            features = agent.actor.actor_net.conv_layers(states)
            mean, _, logits = agent.actor.actor_net(states)
            feature_variation = features.std(dim=0, unbiased=False).mean().item()
            action_variation = mean.std(dim=0, unbiased=False).mean().item()
            buttons = logits.sigmoid().mean(dim=0).tolist()
        print(f"actor_health step {step} feature_variation {feature_variation:.8g} action_variation {action_variation:.8g} mean_pA {buttons[0]:.4f} mean_pB {buttons[1]:.4f} mean_pR {buttons[2]:.4f}", flush=True)
    finally:
        random.setstate(rng_state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--init-from-checkpoint", type=Path)
    source.add_argument("--from-scratch", action="store_true", help="initialize model weights and replay from scratch")
    source.add_argument("--resume", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--memory-len", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=None, help="random seed for a new run; ignored on resume")
    parser.add_argument("--save-initial", action="store_true", help="save the initialized state before the first episode")
    parser.add_argument("--actor-activation", choices=("relu", "leaky_relu"), default=None,
                        help="actor activation for new runs; defaults to leaky_relu")
    parser.add_argument("--block-episodes", type=int, default=3)
    parser.add_argument("--checkpoint-every", type=int, default=2000)
    parser.add_argument("--eval-every", type=int, default=96)
    parser.add_argument("--eval-max-steps", type=int, default=2500)
    parser.add_argument("--eval-stall-window", type=int, default=180,
                        help="end an evaluation after this many steps without meaningful forward progress")
    parser.add_argument("--recycle-episodes", type=int, default=6,
                        help="restart the trainer after this many episodes to release native emulator memory; 0 disables")
    parser.add_argument("--max-rss-mib", type=int, default=6144,
                        help="checkpoint and restart mid-episode above this process RAM usage; 0 disables")
    args = parser.parse_args()
    if min(args.episodes, args.block_episodes, args.checkpoint_every, args.eval_max_steps, args.eval_stall_window) < 1 or args.eval_every < 0 or args.recycle_episodes < 0 or args.max_rss_mib < 0:
        parser.error("episode counts, block size, checkpoint interval and evaluation limit must be positive")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("seed must be between 0 and 2**32-1")
    path = args.checkpoint_dir / "latest.pt"
    if not args.resume and path.exists(): raise FileExistsError(path)
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True) if args.resume else None
    if state:
        config = Config(**state["config"])
        if state["block_episodes"] != args.block_episodes: raise ValueError("block schedule differs from checkpoint")
        if args.actor_activation is not None and config.actor_activation != args.actor_activation:
            raise ValueError("actor activation differs from checkpoint")
    else:
        config = Config(memory_len=args.memory_len, checkpoint_dir=str(args.checkpoint_dir),
                        actor_activation=args.actor_activation or "leaky_relu")
        if args.seed is not None:
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = SAC(config, device)
    replay = (ProtectedReplay(TRAIN_COURSES, config.memory_len, state["expert_capacity"])
              if state and state.get("format") == "mk64-multitrack-v4"
              else BalancedReplay(TRAIN_COURSES, config.memory_len))
    agent.memory = replay
    if state:
        restore_checkpoint(state, agent, replay)
        episode, step, best = state["episode"], state["step"], state["best_progress"]
        del state
    elif args.init_from_checkpoint:
        initial = torch.load(args.init_from_checkpoint, map_location="cpu", weights_only=False, mmap=True)
        if initial.get("version") != 1: raise ValueError("expected a trusted single-course SAC checkpoint")
        agent.actor.actor_net.load_state_dict(initial["actor"])
        agent.critic.critic_net.load_state_dict(initial["critic"])
        agent.critic.target_net.load_state_dict(initial["critic"])
        with torch.no_grad(): agent.entropy.log_alpha.copy_(initial["log_alpha"])
        agent.entropy.alpha = agent.entropy.log_alpha.exp()
        print(f"Initialized from {initial['config']['course']} step {initial['step']}; fresh optimizers and replay", flush=True)
        del initial
        episode, step, best = 0, 0, {}
    else:
        print("Initialized from scratch; random model weights, fresh optimizers and empty replay", flush=True)
        episode, step, best = 0, 0, {}
    print(f"Starting episode {episode+1} at step {step}; replay {[len(replay.buckets[c]) for c in TRAIN_COURSES]}; actor_activation {config.actor_activation}", flush=True)
    if isinstance(replay, ProtectedReplay):
        print(f"Protected expert replay {[len(replay.expert.buckets[c]) for c in TRAIN_COURSES]}; online replay {[len(replay.online.buckets[c]) for c in TRAIN_COURSES]}; target split 50/50 when each online bucket has data", flush=True)
    segment_start_episode = episode
    stop = False
    def on_stop(signum, frame):
        nonlocal stop
        stop = True
        print("Stop requested; saving after current step", flush=True)
    signal.signal(signal.SIGINT, on_stop)
    signal.signal(signal.SIGTERM, on_stop)
    envs = {}
    preview = LivePreview(4) if args.preview else None
    last_saved = step
    def save(ep):
        nonlocal last_saved
        if preview and preview.enabled:
            preview.pygame.display.set_caption("Mario Kart 64 - saving checkpoint")
        # Persist the schedule with the state in the same atomic write.
        save_checkpoint(path, agent, replay, ep, step, best, args.block_episodes)
        last_saved = step
        print(f"Checkpoint saved step {step} episode_index {ep}", flush=True)
        if preview and preview.enabled:
            preview.pygame.display.set_caption("Mario Kart 64 - training")
    def recycle(ep, reason):
        if reason == "scheduled memory cleanup":
            try:
                log_actor_health(agent, replay, step)
            except Exception as exc:
                print(f"actor_health failed at step {step}: {type(exc).__name__}: {exc}", flush=True)
        save(ep)
        # A stop signal can arrive during the checkpoint write. Do not discard
        # that request by replacing the process with a freshly started trainer.
        if stop:
            print("Stop requested during cleanup; exiting without restart", flush=True)
            return
        print(f"Recycling trainer after episode index {ep}: {reason}", flush=True)
        next_args = sys.argv[1:]
        if not args.resume:
            if args.from_scratch:
                next_args.remove("--from-scratch")
            else:
                i = next(i for i, value in enumerate(next_args) if value == "--init-from-checkpoint" or value.startswith("--init-from-checkpoint="))
                del next_args[i:i + (2 if next_args[i] == "--init-from-checkpoint" else 1)]
            next_args.append("--resume")
        os.execv(sys.executable, [sys.executable, str(Path(__file__).resolve()), *next_args])
    try:
        if args.save_initial and not args.resume:
            save(episode)
        while episode < args.episodes and not stop:
            course = TRAIN_COURSES[(episode // args.block_episodes) % len(TRAIN_COURSES)]
            if course not in envs:
                # Keep only one emulator active on memory-constrained runtimes.
                # Start-line states remain cached, so track switches can reuse them.
                for old_env in envs.values(): old_env.close()
                envs.clear()
                gc.collect()
                envs[course] = make_pixel_env(course, config.frame_skip, 128, config.stack_frames, render_mode="rgb_array" if preview else None)
            env = envs[course]
            episode_started = time.monotonic()
            obs, _ = env.reset()
            window = collections.deque(maxlen=config.stuck_window)
            total = 0.0
            loss_totals = np.zeros(3, dtype=np.float64)
            loss_updates = 0
            for episode_step in range(1, 2501):
                step += 1
                with torch.no_grad():
                    action = agent.actor.choose_action(torch.from_numpy(np.asarray(obs)).unsqueeze(0).float().div(255).to(device)).flatten()
                next_obs, reward, terminated, truncated, info = env.step(action)
                if preview and step % preview.every == 0: preview.show(env.render(), step)
                window.append(reward)
                if episode_step > config.stuck_window and sum(window) <= 0:
                    reward += config.stuck_penalty
                    terminated = True
                replay.push(course, np.asarray(obs), action, reward, np.asarray(next_obs), terminated)
                obs = next_obs
                total += reward
                if len(replay) > max(config.batch_size, config.replay_buffer_warmup):
                    loss_totals += agent.update()
                    loss_updates += 1
                done = terminated or truncated
                if done:
                    episode += 1
                    elapsed = time.monotonic() - episode_started
                    print(f"episode {episode} course {course} reward {total:.2f} progress {info['progress']:.3f} steps {episode_step} total_steps {step} replay {[len(replay.buckets[c]) for c in TRAIN_COURSES]} seconds {elapsed:.1f}", flush=True)
                    if loss_updates:
                        actor_loss, critic_loss, alpha_loss = loss_totals / loss_updates
                        print(f"loss_summary episode {episode} step {step} updates {loss_updates} actor {actor_loss:.6g} critic {critic_loss:.6g} alpha_loss {alpha_loss:.6g} alpha {agent.entropy.alpha.item():.6g}", flush=True)
                if stop or step-last_saved >= args.checkpoint_every:
                    save(episode)
                if not done and not stop and args.max_rss_mib and step % 128 == 0:
                    rss = resident_memory_mib()
                    if rss is not None and rss >= args.max_rss_mib:
                        recycle(episode, f"resident memory {rss:.0f} MiB exceeded {args.max_rss_mib} MiB; episode will restart")
                if done or stop: break
            if not stop and args.eval_every and episode and episode % args.eval_every == 0:
                eval_started = time.monotonic()
                print(f"Evaluation started after episode {episode} step {step}", flush=True)
                if preview and preview.enabled:
                    preview.pygame.display.set_caption("Mario Kart 64 - evaluating (training paused)")
                for old_env in envs.values(): old_env.close()
                envs.clear()
                gc.collect()
                for course in (*TRAIN_COURSES, *HELD_OUT):
                    if stop: break
                    course_started = time.monotonic()
                    result = evaluate_single_policy(agent, dataclasses.replace(config, course=course), args.eval_max_steps, lambda: stop, args.eval_stall_window)
                    if result is not None:
                        elapsed = time.monotonic() - course_started
                        print(f"evaluation course {course} progress {result[0]:.3f} reward {result[1]:.2f} completed {result[2]:.0%} step {step} seconds {elapsed:.1f} eval_steps {result[3]} reason {result[4]}", flush=True)
                    if not stop and args.max_rss_mib:
                        rss = resident_memory_mib()
                        if rss is not None and rss >= args.max_rss_mib:
                            print("Evaluation interrupted for memory cleanup", flush=True)
                            recycle(episode, f"resident memory {rss:.0f} MiB exceeded {args.max_rss_mib} MiB during evaluation")
                elapsed = time.monotonic() - eval_started
                print(f"Evaluation {'interrupted' if stop else 'completed'} after episode {episode} step {step} seconds {elapsed:.1f}", flush=True)
                if preview and preview.enabled:
                    preview.pygame.display.set_caption("Mario Kart 64 - training")
            if (not stop and args.recycle_episodes and episode < args.episodes
                    and episode - segment_start_episode >= args.recycle_episodes):
                recycle(episode, "scheduled memory cleanup")
    finally:
        if (stop or episode >= args.episodes) and step != last_saved:
            save(episode)
        if preview: preview.close()
        for env in envs.values(): env.close()


if __name__ == '__main__': main()
