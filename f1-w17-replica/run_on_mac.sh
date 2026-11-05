#!/usr/bin/env bash
# One-shot setup + render for macOS (also works on Linux).
# Put this file next to w17_replica.py and run in Terminal:
#     bash ~/Downloads/run_on_mac.sh
# Extra arguments are passed to the renderer, e.g.
#     bash ~/Downloads/run_on_mac.sh --views hero side rear --res 1920 1080 --samples 160
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$DIR/w17_replica.py"
ENV="$HOME/.w17_env"            # self-contained Python 3.13 environment (delete it to uninstall)

if [ ! -f "$SCRIPT" ]; then
  echo "w17_replica.py was not found next to this script ($DIR)."
  echo "Put both files in the same folder (e.g. Downloads) and run again."
  exit 1
fi

PY="$ENV/bin/python"
if [ ! -x "$PY" ]; then
  echo "==> Creating a Python 3.13 environment in $ENV (one time only)"
  CONDA=""
  for c in "$(command -v conda 2>/dev/null || true)" "$HOME/anaconda3/bin/conda" "$HOME/opt/anaconda3/bin/conda" \
           "/opt/anaconda3/bin/conda" "$HOME/miniconda3/bin/conda" "$HOME/miniforge3/bin/conda" \
           "/opt/homebrew/Caskroom/miniconda/base/bin/conda" "/opt/miniconda3/bin/conda"; do
    if [ -n "$c" ] && [ -x "$c" ]; then CONDA="$c"; break; fi
  done
  if [ -n "$CONDA" ]; then
    echo "    using conda: $CONDA"
    "$CONDA" create -y -p "$ENV" -c conda-forge --override-channels python=3.13 pip
  elif command -v python3.13 >/dev/null 2>&1; then
    echo "    using $(command -v python3.13)"
    python3.13 -m venv "$ENV"
  else
    echo "    no conda / Python 3.13 found -> installing 'uv' (small, user-level) to fetch Python 3.13"
    if ! command -v uv >/dev/null 2>&1; then
      curl -LsSf https://astral.sh/uv/install.sh | sh
      export PATH="$HOME/.local/bin:$PATH"
    fi
    uv venv --python 3.13 --seed "$ENV"
  fi
fi

if ! "$PY" -c "import bpy, numpy, skimage" >/dev/null 2>&1; then
  echo "==> Installing Blender (bpy, ~400 MB), numpy and scikit-image (one time only)"
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install bpy numpy scikit-image
fi

echo "==> Rendering (images go to $DIR/renders)"
cd "$DIR"
"$PY" "$SCRIPT" "$@"

if [ -d "$DIR/renders" ] && command -v open >/dev/null 2>&1; then
  open "$DIR/renders"
fi
