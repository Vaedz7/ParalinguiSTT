#!/bin/bash
cd "$(dirname "$0")" || exit 1
export PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_OFFLINE=1
mkdir -p results/logs
LOG=results/logs/overnight.log

step() {  # step NAME TRIES COMMAND...
  local name=$1 tries=$2; shift 2
  for n in $(seq 1 "$tries"); do
    echo "$(date '+%H:%M') start $name (try $n)" >>$LOG
    if "$@" >"results/logs/$name.log" 2>&1; then
      echo "$(date '+%H:%M') done  $name" >>$LOG; return 0
    fi
    echo "$(date '+%H:%M') FAIL  $name (exit $?)" >>$LOG
  done
  echo "$(date '+%H:%M') gave up on $name; stopping" >>$LOG; exit 1
}

while pgrep -f run_eval_loop.sh >/dev/null; do sleep 60; done
step eval_original 20 ./.venv/bin/python -u -m eval.run_full_eval
step build_data 10 ./.venv/bin/python -u -m data.build_v2_data
step train 3 ./.venv/bin/python -u -m model.train --subsample --config config_v2.yaml
step compare 20 ./.venv/bin/python -u -m eval.compare_v2
echo "$(date '+%H:%M') ALL DONE: results/v2_comparison.md" >>$LOG
