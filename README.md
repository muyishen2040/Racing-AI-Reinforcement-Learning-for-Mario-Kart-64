# Racing AI: Reinforcement Learning for Mario Kart 64

A headless Gymnasium environment for Mario Kart 64 Time Trials, with
single-track and multi-track Soft Actor-Critic (SAC), behavior cloning (BC),
and checkpoint evaluation.

The emulator is the Mupen64Plus-Next libretro core loaded in-process through
[libretro.py](https://pypi.org/project/libretro.py/). It renders with the
Angrylion software RDP, so no display server, GPU, or Docker is needed.
Rewards and episode ends come from the game's RAM (see `docs/ram_map.md`),
and each reset loads a savestate taken at the green light.

This project started as a fork of [bzier/gym-mupen64plus](https://github.com/bzier/gym-mupen64plus).

## Setup

Use Linux x86_64, Ubuntu under WSL, or a Colab runtime with Python 3.11+
(smoke-tested on 3.12). Supply your own US Mario Kart 64 ROM and the pinned
Mupen64Plus-Next core. A GPU is optional for evaluation and recommended for
training. The emulator itself renders on the CPU.

```bash
git clone https://github.com/muyishen2040/Racing-AI-Reinforcement-Learning-for-Mario-Kart-64.git
cd Racing-AI-Reinforcement-Learning-for-Mario-Kart-64
python3 -m venv .venv
source .venv/bin/activate
# For a CPU-only environment, install the CPU build of PyTorch first.
python -m pip install 'torch>=2.4' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[train,test]'
mkdir -p roms
cp /path/to/your/rom roms/marioKart.n64
bash scripts/fetch_core.sh /path/to/pinned/mupen64plus_next_libretro.so
python -m pytest -q
python scripts/smoke_test.py
```

For GPU training, use a CUDA-enabled PyTorch installation in place of the
CPU wheel. In Colab, clone the repository and run
`python -m pip install -e '.[train,test]'` from the checkout using Colab's
Python and preinstalled PyTorch.

The core installer verifies the exact emulator build used for validation.
Without a source argument it downloads the latest Libretro nightly, which
can differ from the pin as upstream rebuilds it. If the download fails the
hash check, supply a verified copy of the pinned `.so` from the project's
private assets. Keep that binary with your experiment files.
[Emulator validation](docs/validation.md) records the pinned build and its
checks.

For new experiments without the pinned binary, `MK64_ACCEPT_NEW_CORE=1
bash scripts/fetch_core.sh` installs the current build and prints its hash.
Run the emulator tests and smoke test before using it. Keep the original
pin for reproducing the report.

The environment looks for the core at `cores/mupen64plus_next_libretro.so`,
the ROM at `roms/marioKart.n64`, and caches savestates in `.mk64_cache/`.
Override with the `MK64_CORE`, `MK64_ROM`, and `MK64_CACHE` environment
variables or the constructor arguments.

With no emulator assets, run `python -m pytest -q -m 'not emulator'`.
GitHub Actions runs these tests with CPU PyTorch.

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
| `multitrack_sac.py` | Train a shared SAC policy with course-balanced replay |
| `evaluate_checkpoint.py` | Evaluate an actor or full SAC checkpoint and save per-race statistics |
| `test.py` | Evaluate a saved actor or the d3-mini policy and optionally record video |
| `GetExpertData.py` | Record a gamepad or keyboard demonstration to a pickle |
| `record_interventions.py` | Record keyboard corrections when a learned policy stalls |
| `ReplayExpertData.py` | Replay a demonstration |
| `train_bc.py` | Behavior cloning from demonstrations |
| `grad_cam.py` | Grad-CAM video of a demonstration |

Networks live in `src/model.py`. The four training courses are
`LuigiRaceway`, `MooMooFarm`, `KoopaTroopaBeach`, and `ChocoMountain`.
`MarioRaceway` and `KalimariDesert` are held out for evaluation.

## Train from scratch

### Single-track SAC

Use a fresh directory per run. The example below uses a 10,000-transition
buffer, a 2,000-step warmup, and a total budget of 150,000 environment
steps. Change the course and output directory to train a separate policy.

```bash
python -u train_sac.py --course LuigiRaceway --seed 42 --memory-len 10000 \
  --warmup 2000 --total-steps 150000 --checkpoint-dir checkpoints/luigi \
  --log-dir runs/luigi
```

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

For a warm start, use `--init-from-checkpoint /path/to/single-track/latest.pt`
with a fresh output directory. It transfers the actor and critic and resets
entropy, optimizers, and replay. For example, select `--course ChocoMountain`
and supply the 100,000-step Luigi Raceway checkpoint to follow the report's
transfer setup. To compare BC initialization with scratch on Luigi Raceway,
run the same training command twice with distinct output directories and
`--memory-len 5000` in both. Add `--init-bc /path/to/actor_200.pth /path/to/critic_200.pth`
to the BC-initialized run. The two runs use the same RL step budget.

### Behavior cloning

Record demonstrations in a graphical Linux session using a gamepad or
`--keyboard`. Repeat the recording command for each demonstration and select its course with
`--course`. Train on one course's files for a specialist or pass recordings
from all four training courses to fit a joint model. In the BC trainer,
`--course` only selects the course for periodic evaluation.

```bash
mkdir -p demos
python GetExpertData.py demos/luigi_01.pkl --course LuigiRaceway
python -u train_bc.py demos/luigi_*.pkl --course LuigiRaceway \
  --seed 42 --epochs 200 --eval-every 0 --checkpoint-dir checkpoints/bc-luigi

# Put the trusted recordings from the four courses under demos/joint/.
python -u train_bc.py demos/joint/*.pkl --seed 42 --epochs 200 \
  --eval-every 0 --checkpoint-dir checkpoints/bc-joint
```

Both commands save the final actor and critic and write per-epoch losses
to `losses.csv`. A single run loads all
recordings into memory. The original human demonstrations are a separate
input. New recordings allow training from scratch and will produce new
BC weights.

To collect corrections, run `python record_interventions.py checkpoints/bc-luigi/actor_200.pth interventions/luigi --course LuigiRaceway`.
When the actor stalls, use the keyboard to take over and press Enter to
save the clip. Pass the saved `clip_*.pkl` files to `train_bc.py` alongside
the full demonstrations for that course.

### Multi-track SAC

Start from random weights and an empty buffer for a baseline. The trainer
rotates across the four training courses in blocks of episodes and balances
replay batches across courses with data.

```bash
python -u multitrack_sac.py --from-scratch --seed 42 --memory-len 10000 \
  --block-episodes 3 --eval-every 96 --checkpoint-dir checkpoints/multi-scratch
```

To train the protected-replay variant, first train one SAC specialist per
course. Put their full checkpoints in the example directories below.
Collect their demonstrations, build a fresh student from Luigi Raceway's
actor and critic, and launch training from the resulting checkpoint.

```bash
python -u colab/prefill_teachers.py --checkpoint-dir checkpoints/teacher-seed \
  --teacher LuigiRaceway=checkpoints/luigi/latest.pt \
  --teacher MooMooFarm=checkpoints/moo/latest.pt \
  --teacher KoopaTroopaBeach=checkpoints/koopa/latest.pt \
  --teacher ChocoMountain=checkpoints/choco/latest.pt

python colab/build_protected_checkpoint.py \
  --seed-checkpoint checkpoints/teacher-seed/latest.pt \
  --luigi-checkpoint checkpoints/luigi/latest.pt \
  --output-dir checkpoints/multi-protected --alpha 0.05

python -u multitrack_sac.py --resume --checkpoint-dir checkpoints/multi-protected \
  --block-episodes 3 --eval-every 96
```

The protected buffer holds 1,250 specialist transitions and up to 2,500
online transitions per course (15,000 total). Batches balance courses
and use roughly half their samples from each source once every course has
online data. Training replaces the oldest online transitions as each course
fills. Evaluation on the held-out courses leaves the buffer and model weights
untouched. `--eval-every 0` skips periodic races.

### Resume and back up SAC

SAC writes `checkpoints/sac/latest.pt` every 1,000 environment steps and on
a graceful Ctrl+C or SIGTERM. It includes the model and target networks,
optimizers, replay buffer, counters, training configuration, and random
generator states. Checkpoints are written to a temporary file and then
replaced atomically. Use `--checkpoint-every N` to adjust the interval.
For example:

```bash
python -u train_sac.py --resume --checkpoint-dir checkpoints/luigi \
  --total-steps 200000 --log-dir runs/luigi
```

Use `--forward-bias 10` when starting or resuming to set the trainable A-button
bias to 10. This resets the optimizer moments for that parameter only; later
resumes without the flag keep the bias saved in the checkpoint.

`--episodes` and `--total-steps` are total budgets including earlier
training. For multi-track runs, repeat the launch command with `--resume`
in place of `--from-scratch` and keep the same `--block-episodes`. A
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

On Colab, write training checkpoints to local runtime storage and copy
completed snapshots to Drive. For example:

```bash
python colab/checkpoint_mirror.py checkpoints/luigi/latest.pt \
  "/content/drive/MyDrive/MarioKartAI/my-run/latest.pt" --once
```

Omit `--once` to mirror periodically while the trainer runs. Save a separate
named copy before resuming from a checkpoint you want to preserve.

## Evaluate released checkpoints

Download the weights and `SHA256SUMS.txt` from the
[final project release](https://github.com/muyishen2040/Racing-AI-Reinforcement-Learning-for-Mario-Kart-64/releases/tag/final-project-v1).
On Linux, `sha256sum --ignore-missing -c SHA256SUMS.txt` verifies the
assets you downloaded. The four single-track SAC actors are for Luigi
Raceway, Moo Moo Farm, Koopa Troopa Beach, and Choco Mountain. The
multi-track release includes the earlier 133,668-step snapshot and
the 146,207-step checkpoint used in the final report. Use
`actor_200_joint.pth` to evaluate the joint BC policy, or the Luigi
BC actor and critic to initialize the `--init-bc` comparison.

Use a downloaded file on Linux or a path on mounted Drive. To use
Drive in Colab, mount it in a Python cell, then run the shell commands
from the repository. Prefix shell commands with `!` in notebook cells.

```python
from google.colab import drive
drive.mount("/content/drive")
```

**Quick check** using an actor export:

```bash
python evaluate_checkpoint.py /path/to/actor.pth --courses LuigiRaceway \
  --episodes 1 --max-steps 120 --output outputs/eval/quick-check.json
```

**Six-course evaluation** with the report's joint BC settings:

```bash
python evaluate_checkpoint.py "/path/to/actor_200_joint.pth" \
  --courses LuigiRaceway MooMooFarm KoopaTroopaBeach ChocoMountain MarioRaceway KalimariDesert \
  --episodes 5 --seed 42 --max-steps 6000 --stall-window 600 \
  --stall-min-progress 0.01 --steering-std-scale 0.005 --output outputs/eval/joint-bc.json
```

To evaluate a full SAC recovery file, supply its path and add
`--trusted-checkpoint`. Use this flag only for full checkpoints from
the project or another source you trust. Actor exports work without it.
The evaluator reads the actor activation from full checkpoints. Raw actors
default to ReLU. Pass `--actor-activation leaky_relu` for an export trained
with Leaky ReLU.

**Multi-track SAC evaluation** using the report's actor export:

```bash
python evaluate_checkpoint.py "/path/to/sac_multi_track_step_146207_actor.pt" \
  --courses MarioRaceway KalimariDesert \
  --episodes 5 --seed 42 --max-steps 6000 --stall-window 600 \
  --steering-std-scale 0.005 --output outputs/eval/sac-held-out.json
```

The evaluator runs on CPU by default, starts each attempt from the
course's start-line savestate, and uses deterministic actions unless
`--steering-std-scale` is set. That option samples both joystick axes
before squashing and keeps the button decisions deterministic.
The JSON is updated after every attempt. It records the seed, in-game
elapsed time, finish status, best progress in laps, stop reason, and
course-level means and sample standard deviations. The race-time summary
uses finishes only. Choose a fresh output path for each run.

Use identical evaluation flags on both models for a matched comparison.
Sampled trajectories can vary with the software and sampling implementation.
The historical SAC table used deterministic Choco Mountain runs, small
joystick sampling on other courses, and a full step cap on Kalimari Desert.
It also used mixed stopping rules on Mario Raceway and selected training-course
finishes. A fresh matched run can give different summaries.

## Evaluate d3-mini

The d3-mini policy uses the most recent frames to request a steering score and
button decisions from a local System One server. Set up the GPU server in a
separate environment and fetch the model revision used for the project.

```bash
python3.12 -m venv .venv-d3
.venv-d3/bin/pip install torch==2.14.1 torchvision==0.29.1 transformers==5.17.0 \
    'accelerate>=1.10' 'safetensors>=0.6' 'huggingface_hub>=1.0' einops pillow opencv-python-headless \
    flash-linear-attention==0.5.2 ninja
CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=8 \
    .venv-d3/bin/pip install --no-build-isolation causal-conv1d==1.7.0
.venv-d3/bin/hf download vllm-sr/d3-mini --revision df99bf4ca4418bc6908ee68e9b7479af1f3b8800 \
    --local-dir models/d3-mini
bash scripts/serve_d3.sh --hold 4
```

In a separate shell with the training environment active, run
`python test.py --d3-url http://127.0.0.1:8000 --d3-hold 4 --course LuigiRaceway`.
Keep `--d3-hold` aligned with the server's warmup setting. The evaluator writes
decision and episode records to `outputs/eval/`.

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
actions. The released actor contains inference weights only. To resume training,
use a full recovery checkpoint instead. Episodes are capped at 2,500 steps.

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
