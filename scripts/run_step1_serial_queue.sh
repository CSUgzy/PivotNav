#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
followup="$root/results/sft/step1_followup"
checkout="$followup/checkout"
decision="$followup/decision.json"
model_python=${GLANCENAV_MODEL_PYTHON:-/dfs/data/GZY/miniconda3/envs/glancenav/bin/python}
habitat_python=${GLANCENAV_HABITAT_PYTHON:-/dfs/data/GZY/miniconda3/envs/glancenav-habitat/bin/python}

mkdir -p "$followup"
exec 9>"$followup/.serial_queue.lock"
flock -n 9
printf '[%s] Waiting for %s\n' "$(date +%T)" "$decision"
while [[ ! -s "$decision" ]]; do
    sleep 30
done

printf '[%s] Starting S2 smoke on GPU 0\n' "$(date +%T)"
if "$habitat_python" -u "$root/scripts/collect_s2_dagger.py" \
    --decision "$decision" --gpu 0 --per-dataset 2 --max-steps 48 --out "$followup/s2_smoke" \
    >>"$followup/s2_smoke.log" 2>&1; then
    printf '[%s] S2 smoke exited successfully\n' "$(date +%T)"
else
    status=$?
    printf '[%s] S2 smoke exited with code %s. See %s\n' "$(date +%T)" "$status" "$followup/s2_smoke.log"
fi

runner=("$model_python" -u "$checkout/scripts/run_step1_followup.py"
        --decision "$decision" --out "$followup/training"
        --gpus 0,1 --workers-per-gpu 4)
printf '[%s] Starting E1 follow-up on GPUs 0 and 1\n' "$(date +%T)"
"${runner[@]}" >>"$followup/training_queue.log" 2>&1
printf '[%s] Starting E3a on GPUs 0 and 1\n' "$(date +%T)"
"${runner[@]}" --geometry-labels "$root/results/sft/step1_geometry" >>"$followup/e3a_queue.log" 2>&1
printf '[%s] Follow-up queue completed\n' "$(date +%T)"
