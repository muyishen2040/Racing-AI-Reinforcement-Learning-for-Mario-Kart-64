"""Record a human demonstration with a gamepad or keyboard and save it as a pickle.

The pickle holds stacked grayscale observations (what the networks see),
the 5-dim actions, rewards, done flags, the RGB frames for Grad-CAM, and the
lap times. Esc ends the recording early. Without an output path, the
recording goes to recordings/COURSE_NN.pkl with the next unused NN.
Without --course, the script lists the courses and asks for a number.
Usage: python GetExpertData.py [out.pkl] [--course LuigiRaceway] [--keyboard]

Keyboard controls: arrow keys steer, Shift halves the stick deflection,
Z is A (accelerate), X is B (brake), Space is R (hop/drift).
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pygame

from mk64_env.core import JOYSTICK_MAX
from mk64_env.laps import LapTimer
from mk64_env.menu import COURSES
from mk64_env.wrappers import make_pixel_env

WINDOW = (640, 480)
RECORDINGS_DIR = Path("recordings")


def read_gamepad(joystick: pygame.joystick.JoystickType, buttons: tuple[int, int, int]) -> np.ndarray:
    """Return the 5-dim action [joy_x, joy_y, A, B, R] from the first gamepad.

    Stick axes are clipped to 80% of travel and scaled to N64 units; the
    vertical axis is flipped so pushing up gives a positive joy_y.
    """
    pygame.event.pump()
    clip = lambda value: float(np.clip(value, -0.8, 0.8)) * 100.0
    a, b, r = (int(joystick.get_button(index)) for index in buttons)
    return np.array([clip(joystick.get_axis(0)), -clip(joystick.get_axis(1)), a, b, r], dtype=np.float32)


def read_keyboard() -> np.ndarray:
    """Return the 5-dim action [joy_x, joy_y, A, B, R] from held keys.

    Arrow keys give full stick deflection, or half with Shift held.
    """
    pygame.event.pump()
    keys = pygame.key.get_pressed()
    deflection = JOYSTICK_MAX / 2 if keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT] else JOYSTICK_MAX
    joy_x = deflection * (int(keys[pygame.K_RIGHT]) - int(keys[pygame.K_LEFT]))
    joy_y = deflection * (int(keys[pygame.K_UP]) - int(keys[pygame.K_DOWN]))
    return np.array([joy_x, joy_y, keys[pygame.K_z], keys[pygame.K_x], keys[pygame.K_SPACE]], dtype=np.float32)


def ask_course() -> str:
    """Print the numbered course list and return the course that the user picks."""
    names = list(COURSES)
    for number, name in enumerate(names, start=1):
        print(f"{number:2d}. {name}")
    while True:
        choice = input(f"course number (1-{len(names)}): ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(names):
            return names[int(choice) - 1]
        print(f"enter a number from 1 to {len(names)}")


def next_recording_path(course: str) -> Path:
    """Return recordings/COURSE_NN.pkl with NN one above the highest existing index for the course."""
    indices = [int(path.stem.rsplit("_", 1)[1]) for path in RECORDINGS_DIR.glob(f"{course}_[0-9][0-9]*.pkl")]
    return RECORDINGS_DIR / f"{course}_{max(indices, default=0) + 1:02d}.pkl"


def main() -> None:
    """Drive one episode in real time and write the recording."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", nargs="?", type=Path, help="pickle path (default: recordings/COURSE_NN.pkl)")
    parser.add_argument("--course", choices=list(COURSES), help="course name (default: ask)")
    parser.add_argument("--frame-skip", type=int, default=4)
    parser.add_argument("--keyboard", action="store_true", help="read the keyboard instead of a gamepad")
    parser.add_argument("--buttons", type=int, nargs=3, default=(0, 1, 7), metavar=("A", "B", "R"), help="gamepad button indices")
    args = parser.parse_args()
    if args.course is None:
        args.course = ask_course()
    output = args.output or next_recording_path(args.course)
    output.parent.mkdir(parents=True, exist_ok=True)

    # pygame.init() would also start audio, which can hang on a stuck WSLg sound server.
    pygame.display.init()
    pygame.joystick.init()
    if args.keyboard:
        read_action = read_keyboard
    else:
        if pygame.joystick.get_count() != 1:
            raise SystemExit(f"expected exactly one gamepad, found {pygame.joystick.get_count()}; use --keyboard without one")
        joystick = pygame.joystick.Joystick(0)
        joystick.init()
        read_action = lambda: read_gamepad(joystick, tuple(args.buttons))
    screen = pygame.display.set_mode(WINDOW)
    pygame.display.set_caption("Mario Kart 64 demonstration (click the window to give it focus)")
    clock = pygame.time.Clock()

    env = make_pixel_env(args.course, frame_skip=args.frame_skip, max_steps=4000, render_mode="rgb_array")
    history = {"obs": [], "frames": [], "action": [], "reward": [], "done": []}
    obs, info = env.reset()
    laps = LapTimer(info)
    done = terminated = False
    total = 0.0
    while not done:
        if any(event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE) for event in pygame.event.get()):
            if history["done"]:
                history["done"][-1] = True
            break
        action = read_action()
        next_obs, reward, terminated, truncated, info = env.step(action)
        laps.update(info)
        done = terminated or truncated
        history["obs"].append(np.asarray(obs))
        history["frames"].append(env.render())
        history["action"].append(action)
        history["reward"].append(reward)
        history["done"].append(done)
        obs = next_obs
        total += reward
        frame = pygame.surfarray.make_surface(np.transpose(env.render(), (1, 0, 2)))
        screen.blit(pygame.transform.scale(frame, WINDOW), (0, 0))
        pygame.display.flip()
        clock.tick(60 // args.frame_skip)
        print(f"reward {reward:+.3f} lap {info['lap']} progress {info['progress']:.3f}", end="\r", flush=True)
    print(f"\ntotal reward {total:.2f} over {len(history['action'])} steps")
    lap_text = " ".join(f"{seconds:.2f}" for seconds in laps.times) or "none"
    if terminated:
        print(f"lap times {lap_text} s, race time {sum(laps.times):.2f} s")
    else:
        print(f"race not finished, completed lap times: {lap_text}")
    history["lap_times"] = laps.times
    with open(output, "wb") as f:
        pickle.dump(history, f)
    print(f"saved {output}")
    env.close()


if __name__ == "__main__":
    main()
