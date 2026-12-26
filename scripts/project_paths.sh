# Source from a launcher after it sets project_root.
bmt_root="${BM_ROOT:-}"
if [[ -z "$bmt_root" && -d "$project_root/../FastRender-pcflow2" && "${project_root%/*}" == */code ]]; then
    bmt_root="$project_root/../.."
fi

if [[ -n "${PYTHON:-}" ]]; then
    python_bin="$PYTHON"
elif [[ -n "$bmt_root" && -x "$bmt_root/code/FastRender-pcflow2/.venv/bin/python" ]]; then
    python_bin="$bmt_root/code/FastRender-pcflow2/.venv/bin/python"
elif [[ -x "$project_root/.venv/bin/python" ]]; then
    python_bin="$project_root/.venv/bin/python"
else
    python_bin="python3"
fi
