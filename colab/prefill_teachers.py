"""Seed a fresh balanced multi-track replay buffer with specialist rollouts.

Checkpoints are taken between rollouts and can be resumed after interruption.
The resulting ``latest.pt`` is compatible with ``multitrack_sac --resume``.
"""
from __future__ import annotations

import argparse
import gc
import random
import signal
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mk64_env.wrappers import make_pixel_env
from multitrack_sac import BalancedReplay, TRAIN_COURSES, restore_checkpoint, save_checkpoint
from src.model import ActorNet
from train_sac import Config, SAC, set_forward_bias


def load_teacher(path: Path, course: str, device: torch.device) -> ActorNet:
    """Load a trusted actor-only release or a matching full checkpoint."""
    data = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if isinstance(data, dict) and "actor" in data:
        if data.get("config", {}).get("course") != course:
            raise ValueError(f"Teacher checkpoint does not match {course}")
        weights = data["actor"]
        activation = data["config"].get("actor_activation", "relu")
        print(f"Teacher {course}: step {data.get('step')}", flush=True)
    else:
        weights, activation = data, "relu"
        print(f"Teacher {course}: actor-only weights", flush=True)
    actor = ActorNet(80, activation=activation).to(device)
    actor.load_state_dict(weights)
    actor.eval()
    del data, weights
    gc.collect()
    return actor


def teacher_action(actor: ActorNet, obs, device: torch.device) -> np.ndarray:
    """Sample from the specialist's trained policy, as in SAC training."""
    with torch.no_grad():
        state = torch.from_numpy(np.asarray(obs)).unsqueeze(0).float().div_(255).to(device)
        mean, std, logits = actor(state)
        continuous = torch.tanh(torch.distributions.Normal(mean, std).sample()) * 80
        binary = torch.distributions.Bernoulli(logits=logits).sample()
        return torch.cat((continuous, binary), dim=-1).cpu().numpy().flatten()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--teacher", action="append", required=True, metavar="COURSE=PATH")
    parser.add_argument("--per-course", type=int, default=1250)
    parser.add_argument("--capacity", type=int, default=10000)
    parser.add_argument("--block-episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    teachers = {}
    for item in args.teacher:
        course, sep, path = item.partition("=")
        if not sep or course not in TRAIN_COURSES or course in teachers:
            parser.error(f"invalid or duplicate teacher: {item}")
        teachers[course] = Path(path)
    if set(teachers) != set(TRAIN_COURSES):
        parser.error("provide exactly one teacher for each training course")
    if args.capacity % len(TRAIN_COURSES) or not 0 < args.per_course <= args.capacity // len(TRAIN_COURSES):
        parser.error("per-course must fit in an evenly divided replay capacity")
    partial = args.checkpoint_dir / "prefill.pt"
    final = args.checkpoint_dir / "latest.pt"
    if final.exists():
        raise FileExistsError(f"Refusing to replace {final}")
    if partial.exists() != args.resume:
        raise ValueError("Use --resume exactly when a partial prefill checkpoint exists")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = Config(memory_len=args.capacity, replay_buffer_warmup=5000,
                    checkpoint_dir=str(args.checkpoint_dir), actor_activation="relu")
    agent = SAC(config, device)
    replay = BalancedReplay(TRAIN_COURSES, args.capacity)
    agent.memory = replay
    if args.resume:
        state = torch.load(partial, map_location="cpu", weights_only=False, mmap=True)
        if state["block_episodes"] != args.block_episodes or state["config"]["memory_len"] != args.capacity:
            raise ValueError("Partial prefill settings differ")
        restore_checkpoint(state, agent, replay)
        del state
    else:
        set_forward_bias(agent, 10.0)
    stop = False
    def request_stop(signum, frame):
        nonlocal stop
        stop = True
        print("Stop requested; saving partial replay", flush=True)
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    for course in TRAIN_COURSES:
        if len(replay.buckets[course]) > args.per_course:
            raise ValueError("Partial checkpoint contains too many samples")
        if len(replay.buckets[course]) == args.per_course:
            continue
        actor = load_teacher(teachers[course], course, device)
        env = make_pixel_env(course, config.frame_skip, 128, config.stack_frames)
        try:
            obs, _ = env.reset()
            since_save = 0
            while len(replay.buckets[course]) < args.per_course and not stop:
                action = teacher_action(actor, obs, device)
                next_obs, reward, terminated, truncated, info = env.step(action)
                replay.push(course, np.asarray(obs), action, reward, np.asarray(next_obs), terminated)
                obs = next_obs
                since_save += 1
                count = len(replay.buckets[course])
                if count % 250 == 0:
                    print(f"prefill course {course} transitions {count}/{args.per_course} progress {info['progress']:.3f}", flush=True)
                if since_save >= 625 or count == args.per_course or stop:
                    save_checkpoint(partial, agent, replay, 0, 0, {}, args.block_episodes)
                    since_save = 0
                    print(f"Partial prefill saved: {[len(replay.buckets[c]) for c in TRAIN_COURSES]}", flush=True)
                if (terminated or truncated) and count < args.per_course and not stop:
                    obs, _ = env.reset()
        finally:
            env.close()
            del actor
            gc.collect()
        if stop:
            return
    save_checkpoint(final, agent, replay, 0, 0, {}, args.block_episodes)
    print(f"PREFILL COMPLETE: {[len(replay.buckets[c]) for c in TRAIN_COURSES]}; saved {final}", flush=True)


if __name__ == "__main__":
    main()
