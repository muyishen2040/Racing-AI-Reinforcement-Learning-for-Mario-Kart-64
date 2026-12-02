# Working in this repository

This repository contains a Mario Kart 64 Time Trial environment, single-
and multi-track SAC, behavior cloning, and evaluation commands. Start with
the [README](README.md) for setup and reproducible run examples.

## Entry points

- `mk64_env/` handles the emulator, starting savestates, rewards, RAM
  telemetry, and the grayscale frame stack.
- `src/model.py` defines the actor and critic. The policy uses four stacked
  grayscale frames and emits two joystick values and three button decisions.
- `train_sac.py` trains or resumes one course. `train_bc.py` fits weights
  from trusted `GetExpertData.py` recordings.
- `multitrack_sac.py` rotates through four training courses. Keep Mario
  Raceway and Kalimari Desert out of training replay. The `colab/` scripts
  prefill specialist replay, build the protected variant, and mirror
  completed checkpoints. They run in a normal Linux shell as well.
- `evaluate_checkpoint.py` evaluates raw BC/SAC actor weights and full SAC
  checkpoints. `test.py` provides preview and video recording for an actor.

## Validate changes

Run commands from the repository root on Linux x86_64 or Ubuntu under
WSL. Install with `python -m pip install -e '.[train,test]'`.

```bash
python -m pytest -q -m 'not emulator'
python -m compileall -q mk64_env scripts src colab train_sac.py train_bc.py multitrack_sac.py evaluate_checkpoint.py
bash -n scripts/fetch_core.sh
```

With the verified core and a US ROM in the README's default locations, run
`python -m pytest -q` and `python scripts/smoke_test.py`. For changes to
training or evaluation, run a short job with a new checkpoint or output
directory and verify that the checkpoint reloads or the JSON contains
the expected attempts. Mention which checks used the real emulator.

## Runs and artifacts

- Keep ROMs, emulator binaries, demonstrations, weights, checkpoint bundles,
  savestates, logs, and credentials outside tracked files. Use environment
  variables or CLI paths to refer to them.
- Actor exports are for inference and warm starts when paired with a critic.
  Recovery checkpoints include replay and optimizer/RNG state. Use trusted
  recovery files only, and preserve an original copy when continuing
  training. Keep existing checkpoint formats loadable.
- Record the Git revision, checkpoint identifier, courses, seed range,
  step cap, stall rule, and action sampling settings with evaluation results.
  Keep per-attempt results so finish rates, finish times, and progress
  can be computed separately.
- Use a fresh directory for each experiment. Keep training writes on local
  storage and mirror verified snapshots if running in an ephemeral runtime.
