#!/usr/bin/env bash
# Run from any directory; hardware settings live beside this launcher.
set -euo pipefail

ur3_project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "$ur3_project_dir"
ur3_demo_base="$ur3_project_dir/outputs/ur3_teleop_replay"
ur3_latest_file="$ur3_demo_base/latest.txt"

case "${1:---help}" in
  record)
    shift
    ur3_record_overrides=()
    while (( $# )); do
      case "$1" in
        --speed=*)
          ur3_speed="${1#*=}"
          shift
          ;;
        --speed)
          if (( $# < 2 )); then
            echo "--speed requires a positive number." >&2
            exit 2
          fi
          ur3_speed="$2"
          shift 2
          ;;
        *)
          echo "Usage: bash examples/ur3_robotiq/demo.sh record [--speed=2]" >&2
          exit 2
          ;;
      esac
      if [[ ! "$ur3_speed" =~ ^([0-9]+([.][0-9]+)?|[.][0-9]+)$ || ! "$ur3_speed" =~ [1-9] ]]; then
        echo "--speed requires a positive number, for example 1, 2 or 0.5." >&2
        exit 2
      fi
      ur3_record_overrides=(--teleop.speed_scale="$ur3_speed")
    done
    ur3_demo_name="demo_$(date +%Y%m%d_%H%M%S_%N)"
    ur3_dataset_root="$ur3_demo_base/$ur3_demo_name"
    echo "Recording actions/state without cameras: $ur3_dataset_root"
    echo "Auto-home before recording; A: save episode; X: rerecord (auto-home); B: finish."
    uv run --active --no-project python -m lerobot.scripts.lerobot_record \
      --config_path=examples/ur3_robotiq/teleop_record.yaml \
      --dataset.repo_id="local/$ur3_demo_name" \
      --dataset.root="$ur3_dataset_root" \
      "${ur3_record_overrides[@]}"
    # Only successful runs become the default replay source.
    if [[ ! -f "$ur3_dataset_root/meta/episodes/chunk-000/file-000.parquet" ]]; then
      echo "No saved episode; keeping the previous replay source." >&2
      exit 1
    fi
    printf '%s\n' "$ur3_dataset_root" > "$ur3_latest_file"
    echo "Saved. Replay this recording with: bash examples/ur3_robotiq/demo.sh replay"
    ;;
  replay)
    if (( $# > 3 )); then
      echo "Usage: bash examples/ur3_robotiq/demo.sh replay [dataset_directory] [episode]" >&2
      exit 2
    fi
    ur3_dataset_root="${2:-}"
    if [[ -z "$ur3_dataset_root" ]]; then
      if [[ ! -f "$ur3_latest_file" ]]; then
        echo "No recording selected. Record first, or pass a dataset directory after replay." >&2
        exit 2
      fi
      IFS= read -r ur3_dataset_root < "$ur3_latest_file"
    fi
    if [[ ! -f "$ur3_dataset_root/meta/info.json" ]]; then
      echo "Dataset metadata not found: $ur3_dataset_root/meta/info.json" >&2
      exit 2
    fi
    ur3_episode="${3:-0}"
    if [[ ! "$ur3_episode" =~ ^[0-9]+$ ]]; then
      echo "Episode must be a non-negative integer." >&2
      exit 2
    fi
    ur3_video_dir="$ur3_project_dir/outputs/ur3_replay_videos/replay_$(date +%Y%m%d_%H%M%S_%N)"
    echo "Replay source: $ur3_dataset_root; episode: $ur3_episode"
    echo "Live videos: $ur3_video_dir"
    echo "Auto-home before replay and live video recording. Restore the block position before starting."
    exec uv run --active --no-project python -m lerobot.scripts.lerobot_replay \
      --config_path=examples/ur3_robotiq/replay_video.yaml \
      --dataset.repo_id="local/$(basename -- "$ur3_dataset_root")" \
      --dataset.root="$ur3_dataset_root" \
      --dataset.episode="$ur3_episode" \
      --video_output_dir="$ur3_video_dir"
    ;;
  -h|--help)
    echo "Usage: bash examples/ur3_robotiq/demo.sh record [--speed=2]"
    echo "       bash examples/ur3_robotiq/demo.sh replay [dataset_directory] [episode]"
    echo "Replay accepts the recording directory containing meta/info.json, not an individual parquet file."
    ;;
  *)
    echo "Unknown command: $1 (use record or replay)" >&2
    exit 2
    ;;
esac
