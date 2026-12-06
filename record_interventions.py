"""Let an actor drive and record only the steps where you take over (HG-DAgger).

The actor pauses when its best progress stays the same for --stall-seconds.

  0-5        rewind that many seconds before the stall
  game keys  take over (controls of GetExpertData.py --keyboard)
  Enter      keep the clip and hand control back to the actor
  Backspace  discard the clip
  Esc        keep the clip and end the session

Clips go to OUTPUT_DIR/clip_NNN.pkl. train_bc.py takes them together with full
recordings because they use the GetExpertData.py format.

Usage: python record_interventions.py ACTOR OUTPUT_DIR [--course LuigiRaceway]
"""

from __future__ import annotations

import argparse
import copy
import pickle
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pygame
import torch

from GetExpertData import WINDOW, read_keyboard
from mk64_env.env import EnvSnapshot
from mk64_env.wrappers import make_pixel_env
from src.model import ActorNet

STEPS_PER_SECOND = 15  # at the default frame skip of 4
MAX_REWIND_SECONDS = 5
# More torch threads spin-wait while preparing each observation and take CPU time from the emulator.
TORCH_THREADS = 2
REWIND_KEYS = {getattr(pygame, f"K_{seconds}"): seconds for seconds in range(MAX_REWIND_SECONDS + 1)}


@dataclass(frozen=True)
class Checkpoint:
    snapshot: EnvSnapshot
    frame_stack: deque
    obs: np.ndarray
    info: dict[str, Any]


@dataclass
class Timeline:
    actions: list[np.ndarray] = field(default_factory=list)
    checkpoints: dict[int, Checkpoint] = field(default_factory=dict)

    def copy(self) -> Timeline:
        return Timeline(list(self.actions), dict(self.checkpoints))

    def checkpoint(self, env: Any, obs: np.ndarray, info: dict[str, Any]) -> None:
        step = len(self.actions)
        self.checkpoints[step] = Checkpoint(env.unwrapped.snapshot(), copy.copy(env.obs_queue), obs, info)
        oldest = step - (MAX_REWIND_SECONDS + 1) * STEPS_PER_SECOND
        for old in [s for s in self.checkpoints if s < oldest]:
            del self.checkpoints[old]

    def add(self, env: Any, action: np.ndarray, obs: np.ndarray, info: dict[str, Any]) -> None:
        self.actions.append(action)
        if len(self.actions) % STEPS_PER_SECOND == 0:
            self.checkpoint(env, obs, info)

    def truncate(self, step: int) -> None:
        del self.actions[step:]
        for later in [s for s in self.checkpoints if s > step]:
            del self.checkpoints[later]

    def seek(self, env: Any, target: int) -> tuple[np.ndarray, dict[str, Any]]:
        start = max(s for s in self.checkpoints if s <= target)
        point = self.checkpoints[start]
        env.unwrapped.restore(point.snapshot)
        env.obs_queue = copy.copy(point.frame_stack)
        obs, info = point.obs, point.info
        for action in self.actions[start:target]:
            obs, _, _, _, info = env.step(action)
        return obs, info


class Session:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        torch.set_num_threads(TORCH_THREADS)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.actor = ActorNet(80).to(self.device)
        self.actor.load_state_dict(torch.load(args.actor, map_location=self.device, weights_only=True))
        self.actor.eval()
        # pygame.init() would also start audio, which can hang on a stuck WSLg sound server.
        pygame.display.init()
        pygame.font.init()
        self.screen = pygame.display.set_mode(WINDOW)
        self.font = pygame.font.Font(None, 24)
        self.clock = pygame.time.Clock()
        self.env = make_pixel_env(args.course, render_mode="rgb_array")
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.next_clip = len(list(self.output_dir.glob("clip_*.pkl")))
        self.kept: list[int] = []
        self.timeline = Timeline()
        self.set_mode("starting")

    def actor_action(self, obs: np.ndarray) -> np.ndarray:
        state = torch.from_numpy(np.asarray(obs)).unsqueeze(0).float().div(255).to(self.device)
        with torch.no_grad():
            mean, _, binary_logits = self.actor(state)
        continuous = (torch.tanh(mean) * 80).squeeze(0).cpu().numpy()
        binary = (binary_logits >= 0).float().squeeze(0).cpu().numpy()
        return np.concatenate([continuous, binary]).astype(np.float32)

    def set_mode(self, mode: str) -> None:
        pygame.display.set_caption(f"{mode}: {self.args.course} (Mario Kart 64 interventions)")

    def draw(self, frame: np.ndarray | None, lines: list[str]) -> None:
        if frame is None:
            self.screen.fill((0, 0, 0))
        else:
            image = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
            self.screen.blit(pygame.transform.scale(image, WINDOW), (0, 0))
        y = 6
        for line in lines:
            text = self.font.render(line, True, (255, 255, 255))
            box = pygame.Surface((text.get_width() + 8, text.get_height() + 4), pygame.SRCALPHA)
            box.fill((0, 0, 0, 170))
            self.screen.blit(box, (4, y))
            self.screen.blit(text, (8, y + 2))
            y += text.get_height() + 6
        pygame.display.flip()

    @staticmethod
    def key_presses() -> list[int]:
        keys = []
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                keys.append(pygame.K_ESCAPE)
            elif event.type == pygame.KEYDOWN:
                keys.append(event.key)
        return keys

    def drive_actor(self, obs: np.ndarray, info: dict[str, Any]) -> tuple[str, np.ndarray, dict[str, Any]]:
        self.set_mode("actor driving")
        stall_steps = round(self.args.stall_seconds * STEPS_PER_SECOND)
        best, best_step = info["progress"], len(self.timeline.actions)
        while True:
            if pygame.K_ESCAPE in self.key_presses():
                return "quit", obs, info
            action = self.actor_action(obs)
            obs, _, terminated, truncated, info = self.env.step(action)
            self.timeline.add(self.env, action, obs, info)
            step = len(self.timeline.actions)
            if terminated or truncated:
                return "end", obs, info
            if info["progress"] > best:
                best, best_step = info["progress"], step
            elif step - best_step >= stall_steps:
                return "stall", obs, info
            if step % STEPS_PER_SECOND == 0:
                self.draw(None, [
                    f"{self.args.course}: actor driving, {step / STEPS_PER_SECOND:.0f} s, lap {info['lap']}, progress {info['progress']:.2f}",
                    f"Clips kept this session: {len(self.kept)}",
                    "Esc: end",
                ])

    def choose_takeover(
        self, stalled: Timeline, stall_step: int, rewind: int
    ) -> tuple[str, int, np.ndarray, dict[str, Any], np.ndarray]:
        self.set_mode("STALLED")
        oldest = min(stalled.checkpoints)
        target = lambda seconds: max(oldest, stall_step - seconds * STEPS_PER_SECOND)
        obs, info = stalled.seek(self.env, target(rewind))
        # A key still held from the previous clip must not start a new one.
        armed = False
        while True:
            for key in self.key_presses():
                if key == pygame.K_ESCAPE:
                    return "quit", rewind, obs, info, np.zeros(5, np.float32)
                if key in REWIND_KEYS and REWIND_KEYS[key] != rewind:
                    rewind = REWIND_KEYS[key]
                    obs, info = stalled.seek(self.env, target(rewind))
            action = read_keyboard()
            if armed and action.any():
                return "takeover", rewind, obs, info, action
            armed = armed or not action.any()
            shown = (stall_step - target(rewind)) / STEPS_PER_SECOND
            self.draw(self.env.render(), [
                f"STALLED at {stall_step / STEPS_PER_SECOND:.1f} s. Showing {shown:.0f} s earlier, progress {info['progress']:.2f}",
                f"Rewind: {' '.join(f'[{s}]' if s == rewind else str(s) for s in range(MAX_REWIND_SECONDS + 1))}",
                "0-5: rewind   game key: take over   Esc: end",
            ])
            self.clock.tick(60)

    def drive_human(
        self, obs: np.ndarray, info: dict[str, Any], action: np.ndarray
    ) -> tuple[str, dict[str, list], np.ndarray, dict[str, Any]]:
        self.set_mode("RECORDING")
        clip: dict[str, list] = {"obs": [], "frames": [], "action": [], "reward": [], "done": []}
        while True:
            keys = self.key_presses()
            if pygame.K_ESCAPE in keys:
                return "quit", clip, obs, info
            if pygame.K_BACKSPACE in keys:
                return "discard", clip, obs, info
            if pygame.K_RETURN in keys and clip["action"]:
                return "handback", clip, obs, info
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            self.timeline.add(self.env, action, next_obs, info)
            clip["obs"].append(np.asarray(obs))
            clip["frames"].append(self.env.render())
            clip["action"].append(action)
            clip["reward"].append(reward)
            clip["done"].append(terminated or truncated)
            obs = next_obs
            self.draw(self.env.render(), [
                f"RECORDING clip {self.next_clip}: {len(clip['action']) / STEPS_PER_SECOND:.1f} s, progress {info['progress']:.2f}",
                "Enter: hand back   Backspace: discard   Esc: keep and end",
            ])
            if terminated or truncated:
                return "end", clip, obs, info
            self.clock.tick(STEPS_PER_SECOND)
            action = read_keyboard()

    def save(self, clip: dict[str, list], start_step: int, rewind: int) -> None:
        if not clip["action"]:
            return
        clip["done"][-1] = True
        clip.update(course=self.args.course, actor=self.args.actor, start_step=start_step, rewind_seconds=rewind)
        path = self.output_dir / f"clip_{self.next_clip:03d}.pkl"
        with open(path, "wb") as f:
            pickle.dump(clip, f)
        print(f"saved {path}: {len(clip['action'])} steps from step {start_step}, rewind {rewind} s")
        self.kept.append(len(clip["action"]))
        self.next_clip += 1

    def run(self) -> None:
        obs, info = self.env.reset()
        self.timeline.checkpoint(self.env, obs, info)
        while True:
            outcome, obs, info = self.drive_actor(obs, info)
            if outcome != "stall":
                break
            stall_step = len(self.timeline.actions)
            stalled = self.timeline.copy()
            rewind = 0
            while True:
                choice, rewind, obs, info, action = self.choose_takeover(stalled, stall_step, rewind)
                if choice == "quit":
                    return
                start_step = max(min(stalled.checkpoints), stall_step - rewind * STEPS_PER_SECOND)
                self.timeline = stalled.copy()
                self.timeline.truncate(start_step)
                outcome, clip, obs, info = self.drive_human(obs, info, action)
                if outcome != "discard":
                    break
                print(f"discarded a clip of {len(clip['action'])} steps")
            self.save(clip, start_step, rewind)
            if outcome != "handback":
                return

    def close(self) -> None:
        self.env.close()
        pygame.quit()
        print(f"kept {len(self.kept)} clips, {sum(self.kept)} steps ({sum(self.kept) / STEPS_PER_SECOND:.1f} s), in {self.output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("actor", help="actor state_dict file")
    parser.add_argument("output_dir", help="directory for clip_NNN.pkl files, which continue the numbering of existing clips")
    parser.add_argument("--course", default="LuigiRaceway")
    parser.add_argument("--stall-seconds", type=float, default=2.0, help="seconds of unchanged best progress before the actor pauses")
    args = parser.parse_args()
    session = Session(args)
    try:
        session.run()
    finally:
        session.close()


if __name__ == "__main__":
    main()
