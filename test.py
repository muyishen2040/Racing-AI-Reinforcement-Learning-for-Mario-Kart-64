"""Evaluate a saved actor or a d3 System One server for a few episodes and print the returns.

Usage: python test.py checkpoints/sac/actor_best.pth [--episodes 10] [--video out.mp4] [--stochastic --seed 1]
       python test.py --d3-url http://127.0.0.1:8000 [--d3-hold 4] [--episodes 10]

Each run writes a JSON Lines log (--log) of "run", "decision", and "episode" records.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from mk64_env.laps import LapTimer
from mk64_env.video import VideoRecorder
from mk64_env.preview import LivePreview
from mk64_env.wrappers import make_pixel_env
from src.d3_policy import D3Policy
from src.model import ActorNet

Policy = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, dict[str, Any]]]


def actor_policy(actor: ActorNet, device: torch.device, stochastic: bool) -> Policy:
    def act(obs: np.ndarray, frame: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        state = torch.from_numpy(np.asarray(obs)).unsqueeze(0).float().div(255).to(device)
        with torch.no_grad():
            mean, std, binary_logits = actor(state)
        if stochastic:
            continuous = torch.tanh(torch.distributions.Normal(mean, std).sample()) * 80
            binary = torch.distributions.Bernoulli(logits=binary_logits).sample()
        else:
            continuous = torch.tanh(mean) * 80
            binary = (binary_logits >= 0).float()
        action = torch.cat([continuous, binary], dim=-1).cpu().numpy().flatten()
        outputs = {
            "stick_mean": (torch.tanh(mean) * 80).squeeze(0).tolist(),
            "stick_std": std.squeeze(0).tolist(),
            "button_probs": torch.sigmoid(binary_logits).squeeze(0).tolist(),
        }
        return action, outputs

    return act


def d3_policy(d3: D3Policy, stochastic: bool, rng: np.random.Generator) -> Policy:
    """Return a policy that maps (obs, frame) to an action and the server's answers.

    The answers are empty on steps that repeat the last decision.
    """

    def act(obs: np.ndarray, frame: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        decision = d3.act(frame, stochastic=stochastic, rng=rng)
        if not decision.decided:
            return decision.action, {}
        outputs = {
            "steer_score": decision.steer_score,
            "steer_probabilities": decision.steer_probabilities,
            "button_probs": decision.buttons,
        }
        return decision.action, outputs

    return act


def to_json(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"cannot log {type(value).__name__}")


def main() -> None:
    """Run evaluation episodes with the actor or the d3 server, deterministic by default."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("actor", nargs="?", help="actor state_dict file")
    parser.add_argument("--d3-url", default=None, help="d3 System One server URL, used in place of an actor")
    parser.add_argument("--d3-hold", type=int, default=4, help="env steps per d3 decision (15 steps = 1 s)")
    parser.add_argument("--course", default="LuigiRaceway")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--video", default=None, help="write all episodes to this MP4 file")
    parser.add_argument("--preview", action="store_true", help="show emulator frames in a window")
    parser.add_argument("--preview-every", type=int, default=4, help="update the window every N steps")
    parser.add_argument("--stochastic", action="store_true", help="sample actions from the policy distribution")
    parser.add_argument("--seed", type=int, default=None, help="random seed for --stochastic sampling")
    parser.add_argument("--actor-activation", choices=("relu", "leaky_relu"), default="relu",
                        help="actor activation used during training")
    parser.add_argument("--log", default=None, help="JSON Lines log path (default: outputs/eval/<time>.jsonl)")
    args = parser.parse_args()
    if (args.actor is None) == (args.d3_url is None):
        parser.error("give either an actor path or --d3-url")
    # More threads spin-wait while preparing each observation and take CPU time from the emulator.
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.seed is not None:
        torch.manual_seed(args.seed)
    d3 = D3Policy(args.d3_url, hold=args.d3_hold) if args.d3_url else None
    if d3:
        policy = d3_policy(d3, args.stochastic, np.random.default_rng(args.seed))
    else:
        actor = ActorNet(80, activation=args.actor_activation).to(device)
        actor.load_state_dict(torch.load(args.actor, map_location=device, weights_only=True))
        actor.eval()
        policy = actor_policy(actor, device, args.stochastic)
    log_path = Path(args.log or f"outputs/eval/{datetime.now():%Y%m%d-%H%M%S}.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("w")
    print(f"logging to {log_path}", flush=True)

    def write(record: dict[str, Any]) -> None:
        log.write(json.dumps(record, default=to_json) + "\n")
        log.flush()

    write({"type": "run", "start": datetime.now().isoformat(timespec="seconds"), "args": vars(args)})
    env = make_pixel_env(args.course, render_mode="rgb_array")
    recorder = VideoRecorder(args.video, fps=15) if args.video else None
    preview = LivePreview(args.preview_every) if args.preview else None
    step = 0
    episode_returns, episode_progress = [], []
    completed = 0
    for episode in range(args.episodes):
        obs, info = env.reset()
        if d3:
            d3.reset()
        total = 0.0
        done = False
        episode_step = 0
        laps = LapTimer(info)
        decision: dict[str, Any] | None = None
        episode_start = time.perf_counter()
        while not done:
            policy_start = time.perf_counter()
            action, outputs = policy(obs, env.render())
            policy_ms = 1000 * (time.perf_counter() - policy_start)
            if outputs:
                if decision:
                    write(decision)
                decision = {
                    "type": "decision", "episode": episode + 1, "step": episode_step + 1, "action": action,
                    "policy_ms": policy_ms, **outputs, "steps": 0, "reward": 0.0,
                }
            obs, reward, terminated, truncated, info = env.step(action)
            step += 1
            episode_step += 1
            laps.update(info)
            decision["steps"] += 1
            decision["reward"] += reward
            decision.update(info)
            if preview:
                preview.show(env.render(), step)
            total += reward
            done = terminated or truncated
            if recorder:
                recorder.add(env.render())
        if decision:
            write(decision)
        write({
            "type": "episode", "episode": episode + 1, "steps": episode_step, "return": total,
            "progress": info["progress"], "lap": info["lap"], "terminated": terminated,
            "lap_times": laps.times, "wall_s": time.perf_counter() - episode_start,
        })
        print(f"episode {episode + 1}: reward {total:.2f} progress {info['progress']:.3f} lap {info['lap']}")
        episode_returns.append(total)
        episode_progress.append(info["progress"])
        completed += int(terminated)
    if episode_returns:
        print(f"mean reward {np.mean(episode_returns):.2f}, mean progress {np.mean(episode_progress):.3f}, completion rate {completed / len(episode_returns):.1%}")
    log.close()
    if recorder:
        recorder.close()
    if preview:
        preview.close()
    env.close()


if __name__ == "__main__":
    main()
