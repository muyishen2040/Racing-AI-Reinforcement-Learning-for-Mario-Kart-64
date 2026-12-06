# Racing AI: Reinforcement Learning for Mario Kart 64

A headless Gymnasium environment for Mario Kart 64 Time Trials, plus Soft
Actor-Critic, behavior cloning, and Grad-CAM scripts that use it.

The emulator is the Mupen64Plus-Next libretro core loaded in-process through
[libretro.py](https://pypi.org/project/libretro.py/). It renders with the
Angrylion software RDP, so no display server, GPU, or Docker is needed.
Rewards and episode ends come from the game's RAM (see `docs/ram_map.md`),
and each reset loads a savestate taken at the green light.

This project started as a fork of [bzier/gym-mupen64plus](https://github.com/bzier/gym-mupen64plus).

## Setup

Requirements: Linux x86_64, Python 3.11 or newer, and a US Mario Kart 64
ROM. The ROM is not in the repository.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[train,test]"     # drop [train] to skip torch
scripts/fetch_core.sh              # downloads cores/mupen64plus_next_libretro.so
cp /path/to/your/rom roms/marioKart.n64
pytest                             # about 15 s; generates the Luigi Raceway savestate
python scripts/smoke_test.py       # writes outputs/smoke/*.png for a visual check
```

`scripts/fetch_core.sh` checks the core against a pinned SHA-256, because
the libretro buildbot serves only its latest nightly. When upstream rebuilds
the core, the script refuses the download; rerun it with
`MK64_ACCEPT_NEW_CORE=1`, run `pytest`, and update the pin.
`docs/validation.md` records what the pinned build passed.

`pytest -m "not emulator"` runs the tests that need neither the core nor
the ROM. GitHub Actions runs those on every push (`.github/workflows/ci.yml`).

The environment looks for the core at `cores/mupen64plus_next_libretro.so`,
the ROM at `roms/marioKart.n64`, and caches savestates in `.mk64_cache/`.
Override with the `MK64_CORE`, `MK64_ROM`, and `MK64_CACHE` environment
variables or the constructor arguments.

## Environment

```python
import gymnasium as gym
import mk64_env

env = gym.make("MarioKart64/LuigiRaceway-Discrete-v0")   # Discrete(12) steering presets
env = gym.make("MarioKart64/LuigiRaceway-v0")            # Box [joy_x, joy_y, A, B, R]
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

- Observation: RGB frame resized to 120x160 (configurable with `obs_shape`).
- Reward: 100 times the change in course progress (one unit per lap).
- `terminated` when the third lap completes; `truncated` after `max_steps`.
- `info` carries lap, progress, speed, timer, position, and yaw.
- `frame_skip` (default 4) frames per step. One step costs about 30 CPU-ms
  with a single renderer thread; `docs/validation.md` has the measurements
  and the setting for parallel instances.
- Every course in `mk64_env.COURSES` and character in `mk64_env.CHARACTERS`
  is available. The first reset on a new course walks the menus once
  (about 10 s) and caches the savestate.
- Several environments can run in one process; each loads a private copy of
  the core. `gymnasium.vector.AsyncVectorEnv` works too.

`mk64_env.wrappers.make_pixel_env` builds the 4x128x128 grayscale stack that
the training scripts use.

## Scripts

| Script | Purpose |
|---|---|
| `scripts/smoke_test.py` | Drive for a few seconds, save screenshots, and check steering and resets |
| `scripts/random_agent.py` | Run a random or hold-A episode, optionally recording MP4 |
| `scripts/bench.py` | Measure CPU seconds per step, alone and in parallel |
| `train_sac.py` | Soft Actor-Critic with the hybrid action space |
| `test.py` | Evaluate a saved actor, or the d3-mini policy with `--d3-url` |
| `GetExpertData.py` | Record a gamepad or keyboard (`--keyboard`) demonstration to a pickle |
| `record_interventions.py` | Let an actor drive and record only the steps where you take over at its stalls |
| `ReplayExpertData.py` | Replay a demonstration |
| `train_bc.py` | Behavior cloning from demonstrations |
| `scripts/bc_per_track.py` | Train behavior-cloning models (one per track or one for all with `--joint`), plot the losses, and evaluate them |
| `grad_cam.py` | Grad-CAM video of a demonstration |

Networks live in `src/model.py`. The d3-mini client lives in `src/d3_policy.py`.

SAC uses reparameterized joystick actions and a score-function gradient for
the discrete A/B/R buttons. Its entropy target treats the joystick in
normalized [-1, 1] units and targets half the maximum binary-button entropy.
Every 20 training episodes it evaluates the deterministic policy for three
races (up to 1,000 steps each). `--eval-every`, `--eval-episodes`, and
`--eval-max-steps` adjust this; `--eval-every 0` disables evaluation.
Evaluation logs mean progress, reward, and completion rate to TensorBoard;
the highest mean evaluation progress determines `actor_best.pth`. The
training-episode best is saved separately as `actor_training_best.pth`.
Evaluation adds emulator time and its maximum length may limit completion.

## Resuming SAC training

SAC writes `checkpoints/sac/latest.pt` every 1,000 environment steps and on
a graceful Ctrl+C or SIGTERM. It includes the model and target networks,
optimizers, replay buffer, counters, training configuration, and random
generator states. Checkpoints are written to a temporary file and then
replaced atomically. Use `--checkpoint-every N` to adjust the interval.
For example:

```bash
python train_sac.py --memory-len 10000 --preview
# After Ctrl+C and the recovery checkpoint has finished saving:
python train_sac.py --resume --preview
```

Use `--forward-bias 10` when starting or resuming to set the trainable A-button
bias to 10. This resets the optimizer moments for that parameter only; later
resumes without the flag keep the bias saved in the checkpoint.

`--episodes` is the total episode target including earlier episodes. A
checkpoint taken mid-episode resumes at the beginning of that episode, not
the exact emulator frame; any work since the last checkpoint can be lost on
a crash, forced kill, or sudden shutdown. Always stop the training process
gracefully and wait for it to exit before stopping the instance. A replay
buffer can make checkpoints large, and saving temporarily needs enough disk
space for both the old and the new checkpoint. Recovery files use Python
pickle: only load checkpoints from trusted sources.

Old `actor_best.pth`, `critic_best.pth`, and `entropy_best.pth` files are model
weights, not full recovery checkpoints. To start a **new** run from them,
use `python train_sac.py --init-from checkpoints/sac --memory-len 10000`.
This starts a fresh replay buffer and optimizers; it cannot restore the old
run's in-memory state. By default a new run refuses to overwrite an existing
`latest.pt`; use `--resume` or choose another `--checkpoint-dir`.

## Behavior cloning with human interventions

This loop adapts HG-DAgger (Kelly et al., ICRA 2019, arXiv 1810.02890). A
human corrects the states that the learned policy actually reaches.

```bash
COURSES=(LuigiRaceway MooMooFarm KoopaTroopaBeach ChocoMountain)
declare -A REC=([LuigiRaceway]=luigi [MooMooFarm]=moomoo [KoopaTroopaBeach]=koopa [ChocoMountain]=choco)
train_round() {  # train_round R trains the round-R model
  local ARGS=() C
  for C in "${COURSES[@]}"; do
    ARGS+=("$C=recordings/${REC[$C]}_01.pkl,$(ls interventions/$C/clip_*.pkl 2>/dev/null | paste -sd,)")
  done
  python scripts/bc_per_track.py --joint "${ARGS[@]}" --epochs 200 \
    --checkpoint-dir checkpoints/joint_r$1 --output-dir outputs/joint_r$1
}
record_round() {  # record_round R records all tracks at once against the round-R model
  local C
  for C in "${COURSES[@]}"; do
    python record_interventions.py checkpoints/joint_r$1/joint/actor_200.pth interventions/$C --course $C &
  done
  wait
}
```

1. Step 1 (base model): `train_round 0` while `interventions/` is empty.
2. Step 2 (record): `record_round 0`. A window's title starts with STALLED
   when it waits for you.
3. Step 3 (retrain): `train_round 1`.
4. Step 4 (repeat): `record_round 1`, `train_round 2`, and so on.

Record one session per track per round. A second session against the same
model reaches the same first stall because the actor drives deterministically.

## Zero-shot d3-mini policy

`test.py --d3-url` evaluates the [vllm-sr/d3-mini](https://huggingface.co/vllm-sr/d3-mini)
decision model without training. `src/d3_policy.py` sends the last four frames
to a local System One server, with the goal, the controls, and examples as text.
A score question sets joy_x and three yes/no questions set A, B, and R, so the
action has the same `[joy_x, joy_y, A, B, R]` form as the actor's. joy_y is
always 0. The policy decides once every `--d3-hold` env steps (default 4, about
3.75 decisions per second) and repeats the action between decisions. The four
frames are the frames of the last four decisions. The server runs in a
separate virtual environment because the model pins `transformers==5.17.0`.

```bash
python3.12 -m venv .venv-d3
.venv-d3/bin/pip install torch==2.14.1 torchvision==0.29.1 transformers==5.17.0 \
    "accelerate>=1.10" "safetensors>=0.6" "huggingface_hub>=1.0" einops pillow opencv-python-headless \
    flash-linear-attention==0.5.2 ninja
CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=8 \
    .venv-d3/bin/pip install --no-build-isolation causal-conv1d==1.7.0
.venv-d3/bin/hf download vllm-sr/d3-mini --revision df99bf4ca4418bc6908ee68e9b7479af1f3b8800 \
    --local-dir models/d3-mini
scripts/serve_d3.sh                # compiles the model, warms up, and serves on port 8000
python test.py --d3-url http://127.0.0.1:8000 --course LuigiRaceway --episodes 3
```

`scripts/serve_d3.sh` runs `scripts/d3_server_compiled.py`, which compiles the
language layers with `torch.compile` and warms up with a request shaped like the
client's. Give it the same `--hold` as `test.py --d3-hold`, because a request of
another shape compiles again on its first call. `--eager` runs the package's own
`d3_server.py` without compiling. `--model models/d3-nano` serves the 2B
[vllm-sr/d3-nano](https://huggingface.co/vllm-sr/d3-nano), which uses the same
runtime and prompt format:

```bash
.venv-d3/bin/hf download vllm-sr/d3-nano --revision 8198c9f763b046605b2f4827b4999971fa2c92c4 \
    --local-dir models/d3-nano
scripts/serve_d3.sh --model models/d3-nano
```

The server executes code from the model repository, so the download pins a
revision. `flash-linear-attention` and `causal-conv1d` provide GPU kernels.
transformers uses them whenever they are installed, so uninstall them to run
the server on the CPU. causal-conv1d publishes no wheel for torch 2.14, so
the command above compiles it with the local CUDA toolkit (`nvcc`).

## Live preview over VNC

The optional preview shows full-colour emulator frames while the agent still
receives its normal grayscale observations. Install the preview dependencies
with `pip install -e '.[preview]'` (they are also included in `[train]`).
Start a graphical display, then run one of:

```bash
python scripts/random_agent.py --agent straight --steps 1000 --preview
python train_sac.py --preview
python test.py checkpoints/sac/actor_best.pth --preview
```

The window updates every four environment steps by default; use
`--preview-every 1` for more frequent updates or a larger value to reduce
overhead. Closing the window disables the preview without ending training.
Without `--preview` the scripts remain headless. Previewing can slow training.

To evaluate an actor downloaded from a GitHub release, provide its path to
`test.py`. For example, after setting up the emulator and your own ROM:

```bash
python test.py luigi_raceway_sac_step_247898.pt --course LuigiRaceway --episodes 1 --preview --preview-every 1
```

Evaluation uses deterministic actions by default; add `--stochastic` to sample
actions and `--seed` to fix the samples. A deterministic evaluation repeats
the same race exactly (`docs/validation.md`). The released actor contains inference weights only. To resume training,
use a full recovery checkpoint instead. Episodes are capped at 2,500 steps.

`test.py` writes a JSON Lines log to `outputs/eval/<time>.jsonl` or to the
path given with `--log`.

For an EC2 instance, run TigerVNC on the instance bound to localhost and
connect from your computer through an SSH tunnel. For example, after
installing `tigervnc-standalone-server` and `openbox` on Ubuntu:

```bash
vncserver :1 -localhost yes -SecurityTypes None -geometry 1024x768 -xstartup /usr/bin/openbox
export DISPLAY=:1
cd ~/mariokart64
python scripts/random_agent.py --agent straight --steps 1000 --preview
```

This example uses SSH authentication rather than a VNC password: other local
users on the EC2 host can access the display, so use a VNC password or separate
user isolation on a shared machine. Do not expose TCP 5901 to the internet.
From Windows PowerShell, keep this SSH session open and connect a VNC viewer to
`localhost:5901`:

```powershell
ssh -i "$env:USERPROFILE\.ssh\id_ed25519" -L 5901:localhost:5901 ubuntu@<EC2-public-IP>
```

For an EC2 instance and Windows AWS CLI profile, the helper
`powershell -ExecutionPolicy Bypass -File scripts/connect_vnc.ps1 -InstanceId <instance-id> -Profile <profile>` starts
the remote display if needed, opens the tunnel and launches the local
TigerVNC viewer. It assumes the instance is already running and the viewer
is installed at `%LOCALAPPDATA%\mk64-tools\vncviewer.exe`; use its parameters
to override paths or the instance ID. Closing the viewer closes its tunnel.

Stop the display with `vncserver -kill :1` when no longer needed. The instance
continues to incur compute charges until stopped.

## Docker

`Dockerfile` builds a CPU-only image that runs the smoke test by default.
`docs/cloud.md` has the commands and notes for running it on a small cloud VM.

## Documentation

- `docs/ram_map.md`: the RAM addresses behind rewards and episode ends, with evidence.
- `docs/validation.md`: what was tested on which core build, and what was not.
- `docs/cloud.md`: Docker image usage and Azure sizing, cost, and network rules.
