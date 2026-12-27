"""Zero-shot driving policy that asks a d3 System One server for a [joy_x, joy_y, A, B, R] action."""

from __future__ import annotations

import base64
import collections
import dataclasses
import io
import json
import urllib.error
import urllib.request
from dataclasses import dataclass

import numpy as np
from PIL import Image

N_FRAMES = 4
# The prompt timing assumes the env default frame_skip=4 at 60 frames per second.
FRAME_SKIP = 4
GAME_FPS = 60
STATE_TEMPLATE = (
    "Images 1 to 4 are the last four frames of a Mario Kart 64 Time Trial, oldest first. "
    "Each frame comes {frames} game frames (about {ms} ms) after the one before it. Image 4 is the current frame. "
    "The camera is behind the player's kart. The lap counter is at the top left. "
    "The item box is at the top center. The race time is at the top right. "
    "A map of the track is at the right side, and a dot on it shows the kart."
)
CONTEXT_TEMPLATE = """Goal: The player wants to finish three laps as fast as possible. The kart must stay on the paved road. Grass, sand, and walls slow the kart down.

Controls: The control stick steers. Small pushes do not turn the kart at all. A full push turns as hard as steering can. A accelerates, and the kart slows down when A is released. B brakes. When the kart has stopped, holding B drives it backward. R makes the kart hop. Holding R while steering starts a power slide, which turns much more sharply than steering alone. Many turns are too sharp for steering alone, even with the stick pushed fully. On those turns, the kart needs a power slide. The sharpest turns also need A released or B held to slow down.

Timing: The player holds the chosen input for about {ms} ms. Then the player chooses again from new frames.

Examples:
- When the road ahead is straight and the kart points along it, the player centers the stick and holds A.
- When the road ahead starts to turn, the player steers into the turn before the kart reaches it.
- On a sharp turn, the player turns hard. The player pushes the stick far into the turn, holds A, and holds R to power slide.
- When the kart drifts toward the outside wall during a turn, the kart is not turning hard enough. The player steers further into the turn and holds R.
- When a wall fills the screen and the frames do not change, the kart is stuck. The player releases A, holds B, and steers away from the wall."""
STEER_LEVELS = [
    "Turn left as hard as possible",
    "Turn left hard",
    "Turn left",
    "Turn left gently",
    "Go straight",
    "Turn right gently",
    "Turn right",
    "Turn right hard",
    "Turn right as hard as possible",
]
# joy_x of each level in STEER_LEVELS. The game ignores |joy_x| up to 15 and turns little at 20,
# so the smallest nonzero level is 25.
STEER_VALUES = [-80, -60, -35, -25, 0, 25, 35, 60, 80]
assert len(STEER_VALUES) == len(STEER_LEVELS)
STRAIGHT = len(STEER_LEVELS) // 2
assert STEER_VALUES[STRAIGHT] == 0
# The server shows options under the codes "A" and "B", so the option texts avoid naming a button.
HOLD_OR_RELEASE = {"true": "Yes, hold the button", "false": "No, release the button"}
BUTTONS = ("a", "b", "r")


def state_text(hold: int) -> str:
    """Return the request state for decisions made every `hold` env steps."""
    frames = hold * FRAME_SKIP
    return STATE_TEMPLATE.format(frames=frames, ms=round(1000 * frames / GAME_FPS))


def questions(hold: int) -> dict[str, dict]:
    """Return the System One questions for decisions made every `hold` env steps."""
    context = CONTEXT_TEMPLATE.format(ms=round(1000 * hold * FRAME_SKIP / GAME_FPS))
    return {
        "steer": {
            "type": "score",
            "instructions": context + "\n\nHow should the player steer, from left to right?",
            "criteria": STEER_LEVELS,
        },
        "a": {
            "type": "noul",
            "instructions": context + "\n\nShould the player hold A to accelerate?",
            "criteria": HOLD_OR_RELEASE,
        },
        "b": {
            "type": "noul",
            "instructions": context + "\n\nShould the player hold B to brake or to drive backward?",
            "criteria": HOLD_OR_RELEASE,
        },
        "r": {
            "type": "noul",
            "instructions": context + "\n\nShould the player hold R to hop or to power slide?",
            "criteria": HOLD_OR_RELEASE,
        },
    }


def steer_level(weights: np.ndarray) -> int:
    """Return the steering level index for level probabilities `weights`, deciding the direction first.

    The model often splits its probability for a turn across several levels of one side, so the single
    most probable level can be "Go straight" while the turn side holds more probability in total.
    """
    sides = [range(STRAIGHT), range(STRAIGHT, STRAIGHT + 1), range(STRAIGHT + 1, len(weights))]
    side = sides[int(np.argmax([weights[list(levels)].sum() for levels in sides]))]
    return max(side, key=lambda level: weights[level])


def frame_to_data_url(frame: np.ndarray, size: tuple[int, int] | None = None) -> str:
    """Encode an RGB uint8 (H, W, 3) frame as a PNG data URL, resized to `size` (width, height) if given."""
    image = Image.fromarray(np.asarray(frame, dtype=np.uint8))
    if size is not None and image.size != size:
        image = image.resize(size, Image.BILINEAR)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


@dataclass
class D3Decision:
    """The env action and the server's answers that produced it.

    steer_score is the expected steering level (0 is fully left), steer_probabilities holds the
    probability of each level index, and buttons holds the probability of holding A, B, and R.
    decided is False when the action repeats the last decision.
    """

    action: np.ndarray
    steer_score: float
    steer_probabilities: dict[str, float]
    buttons: dict[str, float]
    decided: bool = True


class D3Policy:
    """Client that maps RGB frames to a [joy_x, joy_y, A, B, R] action through a System One server.

    The policy asks the server once every `hold` calls to act() and repeats that action on the
    calls between. Each request holds the frames of the last N_FRAMES decisions. joy_y is always 0.
    Call reset() at the start of each episode.

    Args:
        url: Base URL of the server.
        timeout: Seconds to wait for one reply.
        api_key: Bearer key for a server that sets DECISION_API_KEY.
        image_size: (width, height) of each image sent to the model, or None to send the frames as is.
            The default turns the 640x240 frames from env.render() into the game's 4:3 aspect.
        hold: Env steps per decision.
    """

    def __init__(
        self,
        url: str = "http://127.0.0.1:8000",
        timeout: float = 120.0,
        api_key: str | None = None,
        image_size: tuple[int, int] | None = (640, 480),
        hold: int = 4,
    ):
        if hold < 1:
            raise ValueError(f"hold must be at least 1, got {hold}")
        self.endpoint = url.rstrip("/") + "/v1/systemone"
        self.timeout = timeout
        self.api_key = api_key
        self.image_size = image_size
        self.hold = hold
        self.state = state_text(hold)
        self.questions = questions(hold)
        self.history: collections.deque[str] = collections.deque(maxlen=N_FRAMES)
        self.steps = 0
        self.last: D3Decision | None = None

    def reset(self) -> None:
        """Clear the frame history and the held decision for a new episode."""
        self.history.clear()
        self.steps = 0
        self.last = None

    def observe(self, frame: np.ndarray) -> list[str]:
        """Add one RGB frame to the history and return the history as PNG data URLs, oldest first.

        The first frame fills every slot, as FrameStackObservation does at reset.
        """
        image = frame_to_data_url(frame, self.image_size)
        if not self.history:
            self.history.extend([image] * N_FRAMES)
        else:
            self.history.append(image)
        return list(self.history)

    def answers(self, images: list[str]) -> dict[str, dict]:
        """Return the server's answer to each question, given the image data URLs."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {"state": self.state, "images": images, "questions": self.questions}
        request = urllib.request.Request(self.endpoint, data=json.dumps(body).encode("utf-8"), headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                reply = json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"d3 server returned {exc.code}: {exc.read().decode('utf-8', 'replace')}") from exc
        return reply["answers"]

    def act(self, frame: np.ndarray, stochastic: bool = False, rng: np.random.Generator | None = None) -> D3Decision:
        """Return the action for the newest RGB frame, asking the server once every `hold` calls.

        Deterministic: the side (left levels, straight, or right levels) with the most total probability
        sets the direction, and the most probable level on that side sets joy_x. A button is held when its
        probability is at least 0.5. Stochastic: a steering level and each button are sampled.
        """
        held = self.last is not None and self.steps % self.hold != 0
        self.steps += 1
        if held:
            return dataclasses.replace(self.last, decided=False)
        answers = self.answers(self.observe(frame))
        steer = answers["steer"]
        probabilities = steer["probabilities"]
        buttons = {name: float(answers[name]["noul"]) for name in BUTTONS}
        weights = np.array([probabilities[str(i)] for i in range(len(STEER_LEVELS))], dtype=np.float64)
        weights /= weights.sum()
        if stochastic:
            rng = rng or np.random.default_rng()
            joy_x = STEER_VALUES[rng.choice(len(STEER_LEVELS), p=weights)]
            pressed = [rng.random() < buttons[name] for name in BUTTONS]
        else:
            joy_x = STEER_VALUES[steer_level(weights)]
            pressed = [buttons[name] >= 0.5 for name in BUTTONS]
        action = np.array([joy_x, 0.0, *pressed], dtype=np.float32)
        self.last = D3Decision(action, float(steer["score"]), probabilities, buttons)
        return self.last
