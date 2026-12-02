#!/usr/bin/env bash
# One entry point for each preparation stage. Run from Ubuntu/WSL.
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ACTION="${1:-help}"
if [ "$#" -gt 0 ]; then shift; fi
CONFIG="$PROJECT_DIR/config.json"
if [ "$#" -gt 0 ] && [[ "$1" != --* ]]; then
    CONFIG="$1"
    shift
fi

case "$ACTION" in
    help|-h|--help)
        echo "Usage: bash run.sh STAGE [config.json] [options]"
        echo "Stages: setup check download verify audit benchmark encode split check-loaders action-stats train evaluate plan test"
        exit 0
        ;;
    setup)
        exec bash "$PROJECT_DIR/setup_env.sh" "$CONFIG"
        ;;
    check|download|verify|audit|benchmark|encode|split|check-loaders|action-stats|train|evaluate|plan|test)
        ;;
    *)
        echo "Unknown stage: $ACTION" >&2
        exit 2
        ;;
esac

WORK_ROOT="$(python3 "$PROJECT_DIR/scripts/common.py" --config "$CONFIG" --print-root)"
PYTHON="$WORK_ROOT/.venv-encode/bin/python"
if [ ! -x "$PYTHON" ]; then
    echo "Environment missing. Run: bash run.sh setup" >&2
    exit 1
fi

export PYTHONUNBUFFERED=1
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
case "$ACTION" in
    check) exec "$PYTHON" -m scripts.encoding.check_gpu --config "$CONFIG" ;;
    download) exec "$PYTHON" -m scripts.dataset.download_dataset --config "$CONFIG" ;;
    verify) exec "$PYTHON" -m scripts.dataset.verify_dataset --config "$CONFIG" --sha256 ;;
    audit) exec "$PYTHON" -m scripts.dataset.audit_dataset --config "$CONFIG" ;;
    benchmark) exec "$PYTHON" -m scripts.encoding.benchmark_gpu --config "$CONFIG" ;;
    encode) exec "$PYTHON" -m scripts.encoding.encode_dataset --config "$CONFIG" ;;
    split) exec "$PYTHON" -m scripts.dataset.split_dataset --config "$CONFIG" ;;
    check-loaders) exec "$PYTHON" -m scripts.training.check_loaders --config "$CONFIG" ;;
    action-stats) exec "$PYTHON" -m scripts.training.action_stats --config "$CONFIG" "$@" ;;
    train) exec "$PYTHON" -m scripts.training.train_world_model --config "$CONFIG" "$@" ;;
    evaluate) exec "$PYTHON" -m scripts.training.evaluate_world_model --config "$CONFIG" "$@" ;;
    plan) exec "$PYTHON" -m scripts.dataset.download_dataset --config "$CONFIG" --plan-only ;;
    test) exec "$PYTHON" -m unittest discover -s "$PROJECT_DIR/tests" -v ;;
esac
