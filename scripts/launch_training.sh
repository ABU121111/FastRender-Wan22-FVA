#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/scripts/project_paths.sh"
config_source="${CONFIG_SOURCE:-${CONFIG:-$project_root/configs/train_fva.json}}"
stage="${1:-all}"
if (( $# > 1 )); then echo "Usage: bash scripts/launch_training.sh [all|stage1|stage2]" >&2; exit 2; fi
case "$stage" in all|stage1|stage2) ;; *) echo "Expected all, stage1 or stage2" >&2; exit 2 ;; esac

cd "$project_root"
runtime_dir="$project_root/.cache/launcher"
mkdir -p "$runtime_dir"
runtime_config="$(mktemp "$runtime_dir/train-XXXXXX.json")"
trap 'rm -f -- "$runtime_config"' EXIT

"$python_bin" - "$config_source" "$runtime_config" "$bmt_root" <<'PY'
import json
import os
import sys
from pathlib import Path

config_source, runtime_config = map(Path, sys.argv[1:3])
bmt_root = Path(sys.argv[3]) if sys.argv[3] else None
config = json.loads(config_source.read_text(encoding="utf-8"))
model_root = os.environ.get("MODEL_ROOT") or (bmt_root / "model" if bmt_root else None)
wan_dir = os.environ.get("WAN_MODEL_DIR")
if not wan_dir and model_root:
    wan_dir = Path(model_root) / "Wan2.2-TI2V-5B"
if wan_dir:
    config["model_dir"] = str(Path(wan_dir).expanduser().resolve())

data_dir = os.environ.get("DATASET_DIR") or (bmt_root / "data" / "FastRender" if bmt_root else None)
if data_dir:
    data_dir = Path(data_dir).expanduser().resolve()
    config["dataset_dir"] = str(data_dir)
    if config.get("validation"):
        config["validation"]["data_dir"] = str(data_dir / "validation")

output_root = os.environ.get("OUTPUT_ROOT")
for stage in ("stage1", "stage2"):
    stage_config = config["curriculum"][stage]
    output_dir = Path(stage_config["output_dir"])
    if output_root:
        output_dir = Path(output_root).expanduser() / output_dir.name
    stage_config["output_dir"] = str(output_dir.resolve())

if model_root:
    model_root = Path(model_root).expanduser()
    dists = config["dists"] if "fva" in config else config["curriculum"]["stage2"]["dists"]
    dists["vgg"] = str((model_root / "vgg16.pth").resolve())
    dists["weights"] = str((model_root / "dists.pt").resolve())
runtime_config.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Training config: {runtime_config}", flush=True)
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
