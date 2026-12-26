#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/scripts/project_paths.sh"
cd "$project_root"
BM_ROOT="$bmt_root" exec "$python_bin" "$project_root/scripts/download_models.py" "$@"
