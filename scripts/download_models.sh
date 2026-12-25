#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# The training and MaskDISTS checkouts share <BM_ROOT>/code.
bmt_root="${BM_ROOT:-$(cd "$project_root/../.." && pwd)}"
python_bin="${PYTHON:-$bmt_root/code/FastRender-pcflow2/.venv/bin/python}"
exec "$python_bin" "$project_root/scripts/download_models.py" "$@"
