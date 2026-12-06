#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_ID="rajveer526/raw-video-to-dub"
DATASET_TITLE="raw video to dub"
KERNEL_ID="rajveer526/auto-dub-studio-runner"
KERNEL_DIR="${SCRIPT_DIR}/kaggle_runner"
OUTPUT_DIR="${SCRIPT_DIR}/output"

usage() {
  cat <<EOF
Usage:
  ./dub.sh <video.mp4> <plan.json>   Upload dataset version & push Kaggle runner (exits immediately)
  ./dub.sh --status                  Check Kaggle kernel execution status
  ./dub.sh --fetch                   Download outputs to ./output/ and print sync_report.txt
EOF
}

if [[ $# -eq 1 && "$1" == "--status" ]]; then
  exec kaggle kernels status "${KERNEL_ID}"
fi

if [[ $# -eq 1 && "$1" == "--fetch" ]]; then
  mkdir -p "${OUTPUT_DIR}"
  kaggle kernels output "${KERNEL_ID}" -p "${OUTPUT_DIR}"
  if [[ -f "${OUTPUT_DIR}/sync_report.txt" ]]; then
    echo ""
    cat "${OUTPUT_DIR}/sync_report.txt"
  else
    echo "Warning: ${OUTPUT_DIR}/sync_report.txt not found yet." >&2
  fi
  exit 0
fi

if [[ $# -ne 2 ]]; then
  usage >&2
  exit 1
fi

VIDEO_PATH="$1"
PLAN_PATH="$2"

if [[ ! -f "${VIDEO_PATH}" ]]; then
  echo "Error: video file not found: ${VIDEO_PATH}" >&2
  exit 1
fi
if [[ ! -f "${PLAN_PATH}" ]]; then
  echo "Error: plan file not found: ${PLAN_PATH}" >&2
  exit 1
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

cp -f "${VIDEO_PATH}" "${TMP_DIR}/$(basename "${VIDEO_PATH}")"
cp -f "${PLAN_PATH}" "${TMP_DIR}/plan.json"

cat > "${TMP_DIR}/dataset-metadata.json" <<EOF
{
  "title": "${DATASET_TITLE}",
  "id": "${DATASET_ID}",
  "licenses": [
    {
      "name": "CC0-1.0"
    }
  ]
}
EOF

echo "Staging dataset ${DATASET_ID}..."
kaggle datasets version -p "${TMP_DIR}" -m "New dub job" --dir-mode zip

echo "Pushing headless runner ${KERNEL_ID}..."
kaggle kernels push -p "${KERNEL_DIR}"

echo "Submitted. Monitor with: ./dub.sh --status | Fetch when complete: ./dub.sh --fetch"
