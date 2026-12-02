"""Create a fresh multi-track student with protected specialist replay.

Both inputs are trusted project checkpoints. Never load untrusted pickle files.
"""
from __future__ import annotations

import argparse
import copy
import math
import os
from pathlib import Path

import torch

COURSES = ("LuigiRaceway", "MooMooFarm", "KoopaTroopaBeach", "ChocoMountain")
HELD_OUT = ("MarioRaceway", "KalimariDesert")


def build(seed: dict, teacher: dict, output_dir: Path, alpha: float) -> dict:
    """Build a v4 checkpoint without altering either input checkpoint."""
    if seed.get("format") != "mk64-multitrack-v3" or seed.get("replay_encoding") != "shared_lz4_frames_v1":
        raise ValueError("expected the verified v3 specialist seed checkpoint")
    if tuple(seed["train_courses"]) != COURSES or tuple(seed["held_out"]) != HELD_OUT:
        raise ValueError("unexpected course split")
    counts = [len(seed["replay_by_course"][course]) for course in COURSES]
    if seed["step"] != 0 or seed["episode"] != 0 or not counts[0] or len(set(counts)) != 1:
        raise ValueError("seed must contain the same positive number of specialist transitions per course")
    if teacher.get("version") != 1 or teacher["config"].get("course") != "LuigiRaceway":
        raise ValueError("expected a full Luigi Raceway SAC checkpoint")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    if any(seed[key]["state"] for key in ("actor_optimizer", "critic_optimizer", "entropy_optimizer")):
        raise ValueError("expected fresh optimizers in the seed checkpoint")
    state = dict(seed)
    state["config"] = dict(seed["config"])
    state["config"]["checkpoint_dir"] = str(output_dir)
    state["config"]["actor_activation"] = teacher["config"].get("actor_activation", "relu")
    state["format"] = "mk64-multitrack-v4"
    state["expert_capacity"] = sum(counts)
    state["expert_replay_by_course"] = seed["replay_by_course"]
    state["expert_replay_frame_store"] = seed["replay_frame_store"]
    state["replay_by_course"] = {course: [] for course in COURSES}
    state["replay_frame_store"] = {}
    state["actor"] = teacher["actor"]
    state["critic"] = teacher["critic"]
    state["target"] = copy.copy(teacher["critic"])
    state["log_alpha"] = torch.full_like(seed["log_alpha"], math.log(alpha))
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-checkpoint", type=Path, required=True)
    parser.add_argument("--luigi-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    seed = torch.load(args.seed_checkpoint, map_location="cpu", weights_only=False, mmap=True)
    teacher = torch.load(args.luigi_checkpoint, map_location="cpu", weights_only=False, mmap=True)
    state = build(seed, teacher, args.output_dir, args.alpha)
    args.output_dir.mkdir(parents=True)
    temporary = args.output_dir / "latest.pt.tmp"
    torch.save(state, temporary)
    os.replace(temporary, args.output_dir / "latest.pt")
    per_course = state["expert_capacity"] // len(COURSES)
    print(f"Created protected checkpoint: {per_course} expert transitions per course, "
          f"zero student transitions; alpha {args.alpha}", flush=True)


if __name__ == "__main__":
    main()
