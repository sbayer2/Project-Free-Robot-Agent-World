#!/bin/zsh
# A8 autopilot (docs/UNITY_INTERIOR.md §9): 20 trainings -> measure -> grade, unattended.
# Restartable; works on battery down to A8_MIN_BATT % (default 7), then the watchdog freezes work.
# Launch: nohup caffeinate -is ~/.cache/pfraw-wt/wt-a8/scripts/a8_autopilot.sh > runs/a8/autopilot.out 2>&1 &
set -u
C=${A8_CODE:-$HOME/.cache/pfraw-wt/wt-a8}
P=$HOME/Project-Free-Robot-Agent-World
R=$P/runs/a8
PY=$P/.venv/bin/python
MIN_BATT=${A8_MIN_BATT:-7}
N=${A8_N:-10}
WORLD=pm_a5_loud_cyR1_L3
export PYTHONPATH=$C/src
cd $P; mkdir -p $R
log() { echo "$(date -u +%T) $*" >> $R/progress.log; }
batt_ok() { local b=$(pmset -g batt); [[ $b == *"AC Power"* ]] && return 0
  local pct=$(echo "$b" | grep -Eo '[0-9]+%' | head -1 | tr -d %); (( ${pct:-0} >= MIN_BATT )); }
on_ac() { until batt_ok; do log "waiting: battery below ${MIN_BATT}% and unplugged"; sleep 120; done; }
[[ -n $(pgrep -f "power_watchdog.sh.*a8_autopilot") ]] || nohup $C/scripts/power_watchdog.sh \
    $R/progress.log $MIN_BATT a8_autopilot.sh > $R/watchdog.out 2>&1 &
echo "autopilot code $(git -C $C rev-parse HEAD) start $(date -u +%FT%TZ) $(pmset -g batt | head -1)" >> $R/PROVENANCE.txt
train() {  # cell seed [extra flags]
  local cell=$1 seed=$2; shift 2
  local out=$R/$cell
  if [[ -f $out/metrics.json ]] && $PY -c "import json,sys;h=json.load(open('$out/metrics.json')).get('history',[]);sys.exit(0 if len(h)>=200 else 1)"; then return; fi
  on_ac; log "train $cell"; rm -rf $out
  $PY -m pseudomarble.models.train --data data/$WORLD --epochs 200 --lr 2e-4 --batch-size 16 \
      --seed $seed --out $out "$@" > $out.log 2>&1 || log "FAIL train $cell"
}
# joint and behaviour-only alternate by seed; pair k shares init seed 50+k
for K in $(seq 0 $((N - 1))); do
  train U_s$((50 + K)) $((50 + K))
  train B_p$K $((50 + K)) --render-weight 0
done
for X in U B; do
  [[ -f $R/$X.json ]] && continue
  log "measure $X"
  $PY $C/scripts/crossview_measure.py --data data/$WORLD --runs $R/${X}_*(/) --out $R/$X.json \
      > $R/measure_$X.log 2>&1 || log "FAIL measure $X"
done
PYTHONPATH=$C/scripts $PY $C/scripts/a8_verdicts.py --root $R --out $R/verdicts.json \
    > $R/verdicts.txt 2>&1 || log "FAIL grade"
echo "done $(date -u +%FT%TZ)" >> $R/PROVENANCE.txt
log "DONE"
