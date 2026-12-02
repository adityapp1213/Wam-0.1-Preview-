#!/usr/bin/env bash
# Run this file from WSL. All generated files stay in config.json's work_root.
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${1:-$PROJECT_DIR/config.json}"

if ! command -v python3 >/dev/null || ! command -v git >/dev/null; then
    echo "Install prerequisites in WSL: sudo apt install python3-venv git"
    exit 1
fi

WORK_ROOT="$(python3 "$PROJECT_DIR/scripts/common.py" --config "$CONFIG" --print-root)"
mkdir -p "$WORK_ROOT"/{raw,features,reports,models,third_party,logs}

if ! python3 -m venv "$WORK_ROOT/.venv-encode"; then
    echo "If venv is unavailable: sudo apt install python3-venv"
    exit 1
fi

PYTHON="$WORK_ROOT/.venv-encode/bin/python"
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install torch==2.11.0 torchvision==0.26.0 \
    --index-url https://download.pytorch.org/whl/cu128
"$PYTHON" -m pip install -r "$PROJECT_DIR/requirements.txt"

DINO_DIR="$WORK_ROOT/third_party/dinov2"
REPO_URL="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"]["repository"])' "$CONFIG")"
if [ -e "$DINO_DIR" ]; then
    if [ ! -d "$DINO_DIR/.git" ]; then
        echo "Existing DINOv2 path is not a Git checkout: $DINO_DIR"
        exit 1
    fi
    ACTUAL_URL="$(git -C "$DINO_DIR" remote get-url origin)"
    if [ "$ACTUAL_URL" != "$REPO_URL" ]; then
        echo "Existing checkout has a different origin: $ACTUAL_URL"
        exit 1
    fi
    echo "Keeping existing DINOv2 source revision."
else
    git clone --depth 1 "$REPO_URL" "$DINO_DIR"
fi

"$PYTHON" -m pip check
"$PYTHON" -m pip freeze > "$WORK_ROOT/reports/environment-lock.txt"
git -C "$DINO_DIR" rev-parse HEAD > "$WORK_ROOT/reports/dinov2-source-commit.txt"

echo ""
echo "Environment ready: $PYTHON"
echo "Select that interpreter in your editor."
echo "Next: bash $PROJECT_DIR/run.sh check"
