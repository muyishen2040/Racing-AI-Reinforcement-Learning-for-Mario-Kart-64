"""Evaluate a BC or SAC checkpoint and save per-race results as JSON."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import tempfile
import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from mk64_env import COURSES
from mk64_env.wrappers import make_pixel_env
from src.model import ActorNet


def load_actor(path, device, trusted, activation_override):
    data = torch.load(
        path, map_location="cpu", weights_only=not trusted,
        mmap=zipfile.is_zipfile(path),
    )
    if not isinstance(data, Mapping):
        raise ValueError("Expected an actor state dict or an MK64 training checkpoint")
    if "actor" in data:
        weights = data["actor"]
        config = data.get("config", {})
        step = data.get("step")
    else:
        weights, config, step = data, {}, None
    saved_activation = config.get("actor_activation")
    if activation_override and saved_activation and activation_override != saved_activation:
        raise ValueError("--actor-activation conflicts with the checkpoint")
    activation = saved_activation or activation_override or "relu"
    stack = config.get("stack_frames", 4)
    actor = ActorNet(80, input_shape=(stack, 128, 128), activation=activation)
    actor.load_state_dict(weights)
    return actor.to(device).eval(), {
        "file": path.name, "step": step, "actor_activation": activation,
        "stack_frames": stack, "frame_skip": config.get("frame_skip", 4),
    }


@torch.inference_mode()
def run_race(env, actor, device, args, seed):
    obs, info = env.reset(seed=seed)
    torch.manual_seed(seed)
    start_time = info["timer"]
    best_progress = progress_marker = info["progress"]
    marker_step = 0
    stop_reason = "step_limit"
    for step in range(1, args.max_steps + 1):
        state = torch.from_numpy(np.asarray(obs)).unsqueeze(0).to(device).float().div_(255)
        mean, std, logits = actor(state)
        if args.steering_std_scale:
            mean = mean + torch.randn_like(mean) * std * args.steering_std_scale
        buttons = (logits >= 0).float()
        action = torch.cat((mean.tanh() * 80, buttons), dim=-1).squeeze(0).cpu().numpy()
        obs, _, finished, truncated, info = env.step(action)
        best_progress = max(best_progress, info["progress"])
        if finished:
            stop_reason = "finished"
            break
        if truncated:
            break
        if best_progress >= progress_marker + args.stall_min_progress:
            progress_marker, marker_step = best_progress, step
        if args.stall_window and step - marker_step >= args.stall_window:
            stop_reason = "stalled"
            break
    elapsed = max(0.0, info["timer"] - start_time)
    return {
        "seed": seed, "steps": step, "stop_reason": stop_reason, "finished": bool(finished),
        "elapsed_game_seconds": elapsed, "race_time_seconds": elapsed if finished else None,
        "best_progress_laps": 3.0 if finished else max(0.0, min(3.0, best_progress)),
    }


def summarize(attempts):
    times = [a["race_time_seconds"] for a in attempts if a["finished"]]
    progress = [a["best_progress_laps"] for a in attempts]
    return {
        "attempts": len(attempts),
        "finishes": len(times),
        "mean_time_seconds": statistics.mean(times) if times else None,
        "sd_time_seconds": statistics.stdev(times) if len(times) > 1 else None,
        "mean_progress_laps": statistics.mean(progress),
        "sd_progress_laps": statistics.stdev(progress) if len(progress) > 1 else None,
    }


def save_results(path, result):
    stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="local file or path on mounted Google Drive")
    parser.add_argument("--courses", nargs="+", choices=COURSES, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new JSON file")
    parser.add_argument("--episodes", type=int, default=5, help="attempts per course")
    parser.add_argument("--seed", type=int, default=42, help="first attempt uses this seed")
    parser.add_argument("--max-steps", type=int, default=6000)
    parser.add_argument("--steering-std-scale", type=float, default=0.0,
                        help="joystick sampling scale (0 is deterministic; buttons stay deterministic)")
    parser.add_argument("--stall-window", type=int, default=0, help="steps without new progress; 0 disables")
    parser.add_argument("--stall-min-progress", type=float, default=0.01, help="minimum lap gain to reset stall timer")
    parser.add_argument("--actor-activation", choices=("relu", "leaky_relu"), help="override actor-only default")
    parser.add_argument("--trusted-checkpoint", action="store_true",
                        help="allow pickle deserialization for a trusted full training checkpoint")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2, help="PyTorch CPU threads")
    args = parser.parse_args()
    if min(args.episodes, args.max_steps, args.threads) < 1 or args.stall_window < 0:
        parser.error("episodes, max-steps and threads must be positive; stall-window must be nonnegative")
    if not 0 <= args.seed <= 2**32 - args.episodes:
        parser.error("evaluation seeds must be between 0 and 2**32-1")
    if not math.isfinite(args.steering_std_scale) or args.steering_std_scale < 0:
        parser.error("--steering-std-scale must be finite and nonnegative")
    if not 0 < args.stall_min_progress <= 3:
        parser.error("--stall-min-progress must be in (0, 3]")
    if len(set(args.courses)) != len(args.courses):
        parser.error("each course must be listed once")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    actor, metadata = load_actor(args.checkpoint, device, args.trusted_checkpoint, args.actor_activation)
    result = {
        "checkpoint": metadata,
        "settings": {key: value for key, value in vars(args).items()
                     if key not in {"checkpoint", "output", "trusted_checkpoint"}},
        "courses": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    for course in args.courses:
        attempts = []
        env = make_pixel_env(course, metadata["frame_skip"], 128, metadata["stack_frames"],
                             max_steps=args.max_steps)
        try:
            for seed in range(args.seed, args.seed + args.episodes):
                race = run_race(env, actor, device, args, seed)
                attempts.append(race)
                result["courses"][course] = {"races": attempts, "summary": summarize(attempts)}
                save_results(args.output, result)
                print(f"{course} seed {seed}: {race['stop_reason']}, "
                      f"{race['best_progress_laps']:.3f} laps, {race['elapsed_game_seconds']:.2f} s",
                      flush=True)
        finally:
            env.close()
        print(f"{course}: {summarize(attempts)}", flush=True)


if __name__ == "__main__":
    main()
