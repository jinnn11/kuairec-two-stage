# Source before running: `source scripts/env.sh`
# Activates the repo venv. On macOS, LightGBM needs an OpenMP runtime (libomp);
# if Homebrew's libomp is not installed, reuse the copy bundled with PyTorch.
source .venv/bin/activate
if [ "$(uname)" = "Darwin" ] && [ ! -f /opt/homebrew/opt/libomp/lib/libomp.dylib ]; then
  export DYLD_LIBRARY_PATH="$(python -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')"
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
