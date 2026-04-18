#!/usr/bin/env bash
# ============================================================
#  PredictBot installer — macOS and Linux
# ============================================================
#  What this script does:
#    1. Checks Python 3.10+ is installed
#    2. Creates a local .venv
#    3. Installs Python dependencies
#    4. Downloads the Qwen3.5-4B GGUF model (2.8 GB) via curl
#    5. Locates or prompts for llama-server binary
#    6. Runs a smoke test
#
#  Unlike install.bat, this script does NOT auto-download
#  llama-server because the llama.cpp release archive naming
#  varies across Linux/Mac/ARM/x86/CUDA/Metal combinations.
#  Use your platform's package manager:
#    macOS:           brew install llama.cpp
#    Debian/Ubuntu:   build from github.com/ggml-org/llama.cpp
#    Arch:            pacman -S llama.cpp
#    Any:             grab a release binary from
#                     github.com/ggml-org/llama.cpp/releases
#  Then run install.sh — it detects llama-server on PATH.
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo ""
echo "============================================================"
echo " PredictBot installer (macOS / Linux)"
echo "============================================================"
echo ""

# ---- 1. Python check ----------------------------------------
echo "[1/6] Checking Python..."
if ! command -v python3 >/dev/null 2>&1; then
    echo "ERROR: python3 not found on PATH."
    echo "       Install Python 3.10 or newer:"
    echo "         macOS:          brew install python@3.12"
    echo "         Debian/Ubuntu:  sudo apt install python3.12 python3.12-venv"
    echo "         Arch:           sudo pacman -S python"
    exit 1
fi
PYVER=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
PYMAJOR=$(python3 -c 'import sys; print(sys.version_info.major)')
PYMINOR=$(python3 -c 'import sys; print(sys.version_info.minor)')
if [ "$PYMAJOR" -lt 3 ] || { [ "$PYMAJOR" -eq 3 ] && [ "$PYMINOR" -lt 10 ]; }; then
    echo "ERROR: Python $PYVER is too old. Need 3.10+."
    exit 1
fi
echo "      Found Python $PYVER"
echo ""

# ---- 2. Virtual environment ---------------------------------
echo "[2/6] Creating virtual environment (.venv)..."
if [ -f .venv/bin/python ]; then
    echo "      .venv already exists, skipping."
else
    python3 -m venv .venv
    echo "      .venv created."
fi
# shellcheck source=/dev/null
source .venv/bin/activate
echo ""

# ---- 3. Python deps -----------------------------------------
echo "[3/6] Installing Python dependencies..."
python -m pip install --upgrade pip --quiet
python -m pip install -r requirements.txt
echo "      Dependencies installed."
echo ""

# ---- 4. Qwen3.5-4B GGUF model (2.8 GB, via curl, resumable) --
echo "[4/6] Downloading Qwen3.5-4B UD-Q4_K_XL model (2.8 GB)..."
MODEL_DIR="models--unsloth--Qwen3.5-4B-GGUF/snapshots/e87f176479d0855a907a41277aca2f8ee7a09523"
MODEL_FILE="Qwen3.5-4B-UD-Q4_K_XL.gguf"
MODEL_URL="https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/${MODEL_FILE}"

if [ -f "${MODEL_DIR}/${MODEL_FILE}" ]; then
    echo "      Already present, skipping."
else
    mkdir -p "$MODEL_DIR"
    if ! command -v curl >/dev/null 2>&1; then
        echo "ERROR: curl not installed. Install it (apt/brew/pacman) and re-run."
        exit 1
    fi
    echo "      Downloading from $MODEL_URL"
    echo "      (2.8 GB — expect a few minutes; resume supported via -C -)"
    # -L follow redirects; -C - resume partial download; --fail bail on HTTP 4xx/5xx
    curl -L -C - --fail --retry 3 --retry-delay 2 \
        -o "${MODEL_DIR}/${MODEL_FILE}" "$MODEL_URL"
    echo "      Done."
fi
echo ""

# ---- 5. llama-server locate ---------------------------------
echo "[5/6] Locating llama-server binary..."
if command -v llama-server >/dev/null 2>&1; then
    LLAMA_SERVER_PATH_DETECTED=$(command -v llama-server)
    echo "      Found on PATH: $LLAMA_SERVER_PATH_DETECTED"
elif [ -n "${LLAMA_SERVER_PATH:-}" ] && [ -x "${LLAMA_SERVER_PATH}" ]; then
    LLAMA_SERVER_PATH_DETECTED="$LLAMA_SERVER_PATH"
    echo "      Using LLAMA_SERVER_PATH env var: $LLAMA_SERVER_PATH_DETECTED"
else
    echo ""
    echo "      llama-server NOT found."
    echo "      Install it, then set LLAMA_SERVER_PATH:"
    echo "        macOS:           brew install llama.cpp"
    echo "        Debian/Ubuntu:   build from github.com/ggml-org/llama.cpp"
    echo "        Arch:            sudo pacman -S llama.cpp"
    echo "        Any:             download from github.com/ggml-org/llama.cpp/releases"
    echo ""
    echo "      Then re-run this script, or just export the env var yourself:"
    echo "        export LLAMA_SERVER_PATH=\"/full/path/to/llama-server\""
    echo ""
    echo "      Skipping smoke test."
    exit 0
fi
export LLAMA_SERVER_PATH="$LLAMA_SERVER_PATH_DETECTED"
echo ""

# ---- 6. Smoke test ------------------------------------------
echo "[6/6] Running smoke test (loads model, one prediction, no context)..."
if python -m predictbot predict "Will the sun rise tomorrow?" --no-context --no-reasoning; then
    echo ""
    echo "============================================================"
    echo " Install complete."
    echo ""
    echo " Start the web UI:     python -m predictbot web"
    echo " Ask one question:     python -m predictbot predict \"your question\""
    echo " Interactive CLI:      python -m predictbot predict"
    echo ""
    echo " Note: you may want to add to your shell rc file:"
    echo "   export LLAMA_SERVER_PATH=\"$LLAMA_SERVER_PATH_DETECTED\""
    echo "============================================================"
else
    echo "WARNING: smoke test failed. The rest of the install may still work;"
    echo "         try running:  python -m predictbot web"
    exit 1
fi
