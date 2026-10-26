#!/usr/bin/env bash
set -euo pipefail
ur3_project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "$ur3_project_dir"
if (( $# > 1 )); then
  echo "Usage: bash examples/ur3_robotiq/infer_full_tune_3000.sh [0|2|6|--check]" >&2
  exit 2
fi
ur3_task="${1:-0}"
ur3_log_dir="outputs/ur3_lingbot/full_tune_3000"
case "$ur3_task" in
  --check)
    exec uv run --active --no-project python -m lerobot.scripts.ur3_lingbot_infer \
      --config_path=examples/ur3_robotiq/lingbot_full_tune_3000.yaml \
      --connection_check_only=true \
      --log_path="$ur3_log_dir/connection_check.jsonl"
    ;;
  0|2|6)
    echo "Real hardware inference: step 1000, block $ur3_task; auto-home; maximum 120 seconds."
    echo "Lossless image transport; TCP holds position during closing, then replans."
    echo "Enter q to stop; telemetry: $ur3_log_dir"
    exec uv run --active --no-project python -m lerobot.scripts.ur3_lingbot_infer \
      --config_path=examples/ur3_robotiq/lingbot_full_tune_3000.yaml \
      --dry_run=false \
      --task="Pick up block $ur3_task and place it in the square area." \
      --log_path="$ur3_log_dir/infer_$(date +%Y%m%d_%H%M%S_%N).jsonl"
    ;;
  -h|--help)
    echo "Usage: bash examples/ur3_robotiq/infer_full_tune_3000.sh [0|2|6|--check]"
    ;;
  *)
    echo "Choose block 0, 2 or 6; use --check to verify the server without hardware." >&2
    exit 2
    ;;
esac
