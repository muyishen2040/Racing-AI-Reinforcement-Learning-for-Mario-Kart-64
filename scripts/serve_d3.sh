#!/usr/bin/env bash
# Start a d3 System One server on the GPU for one request at a time (test.py --d3-url).
#
# Usage: scripts/serve_d3.sh [--model DIR] [--eager] [--hold N] [extra server flags]
#   --model DIR  the d3 package directory (default models/d3-mini; models/d3-nano also works).
#   --eager      run the package's own d3_server.py without torch.compile.
#   --hold N     the --d3-hold that test.py will use (default 4); the compiled server warms up for it.
# Environment: PORT (default 8000).
#
# By default this runs scripts/d3_server_compiled.py, which compiles the language layers and warms up
# with a request shaped like the client's before it accepts requests. The model card says the package
# server answers a single request sooner than vLLM Semantic Router Engine mode, which gains only from
# many concurrent requests. The model's fast path (d3_fast.py) runs on AMD GPUs only, so on NVIDIA
# the speed comes from torch.compile and the two kernel packages checked below.
set -euo pipefail
cd "$(dirname "$0")/.."

python=.venv-d3/bin/python
model=models/d3-mini
eager=0
hold=4
extra=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) model="$2"; shift 2 ;;
        --eager) eager=1; shift ;;
        --hold) hold="$2"; shift 2 ;;
        *) extra+=("$1"); shift ;;
    esac
done

if ! nvidia-smi >/dev/null 2>&1; then
    echo "No NVIDIA GPU is visible. Turn the GPU on and try again." >&2
    exit 1
fi

# Without these packages transformers runs slow PyTorch code and only logs a warning.
if ! "$python" -c "import fla, causal_conv1d" 2>/dev/null; then
    echo "Install flash-linear-attention and causal-conv1d in .venv-d3 (see README.md)." >&2
    exit 1
fi

# Keep Triton autotune results on disk, so later starts skip the tuning.
export TRITON_CACHE_AUTOTUNING=1

if [[ $eager -eq 1 ]]; then
    exec "$python" "$model/d3_server.py" --model "$model" --device cuda:0 \
        --port "${PORT:-8000}" "${extra[@]}"
fi
exec "$python" scripts/d3_server_compiled.py --model "$model" --hold "$hold" --port "${PORT:-8000}" "${extra[@]}"
