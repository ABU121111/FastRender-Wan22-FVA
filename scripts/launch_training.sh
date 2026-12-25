#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# The training and MaskDISTS checkouts share <BM_ROOT>/code.
bmt_root="${BM_ROOT:-$(cd "$project_root/../.." && pwd)}"
python_bin="${PYTHON:-$bmt_root/code/FastRender-pcflow2/.venv/bin/python}"
model_root="${MODEL_ROOT:-$bmt_root/model}"
wan_model_dir="${WAN_MODEL_DIR:-$model_root/Wan2.2-TI2V-5B}"
dataset_dir="${DATASET_DIR:-$bmt_root/data/FastRender}"
output_root="${OUTPUT_ROOT:-}"
config_source="${CONFIG_SOURCE:-${CONFIG:-$project_root/configs/train_fva.json}}"
stage="${1:-all}"
if (( $# > 1 )); then echo "Usage: bash scripts/launch_training.sh [all|stage1|stage2]" >&2; exit 2; fi
case "$stage" in all|stage1|stage2) ;; *) echo "Expected all, stage1 or stage2" >&2; exit 2 ;; esac

cd "$project_root"
runtime_dir="$project_root/.cache/launcher"
mkdir -p "$runtime_dir"
runtime_config="$(mktemp "$runtime_dir/train-XXXXXX.json")"
trap 'rm -f -- "$runtime_config"' EXIT

"$python_bin" - "$config_source" "$runtime_config" "$wan_model_dir" "$dataset_dir" "$model_root" "$output_root" <<'PY'
import json
import sys
from pathlib import Path

config_source, runtime_config, wan_dir, data_dir, model_root, output_root = map(Path, sys.argv[1:])
config = json.loads(config_source.read_text(encoding="utf-8"))
if not sys.argv[-1]:
    output_root = Path(config["curriculum"]["stage1"]["output_dir"]).parent
config["model_dir"] = str(wan_dir.resolve())
config["dataset_dir"] = str(data_dir.resolve())
config["validation"]["data_dir"] = str((data_dir / "validation").resolve())
for stage in ("stage1", "stage2"):
    stage_config = config["curriculum"][stage]
    stage_config["output_dir"] = str((output_root / Path(stage_config["output_dir"]).name).resolve())
dists = config["dists"] if "fva" in config else config["curriculum"]["stage2"]["dists"]
dists["vgg"] = str((model_root / "vgg16.pth").resolve())
dists["weights"] = str((model_root / "dists.pt").resolve())
runtime_config.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Training config: {runtime_config}  Output: {output_root.resolve()}", flush=True)
limit = config["memory_limit_gib"]
print("GPU memory limit: full capacity per device" if limit == "auto" else f"GPU memory limit: {limit} GiB", flush=True)
PY

run_stage() {
    echo "Starting $1"
    PYTHON="$python_bin" CONFIG="$runtime_config" \
        bash "$project_root/scripts/train_maskdists.sh" train "$1" --resume
}

if [[ "$stage" == all ]]; then
    run_stage stage1
    run_stage stage2
else
    run_stage "$stage"
fi
