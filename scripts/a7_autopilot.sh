#!/bin/zsh
# A7 autopilot (docs/UNITY_REFLIGHT.md section 10): 70 trainings -> measure -> grade, with
# no session attached. Restartable (each step skips finished work). On battery it keeps
# working down to A7_MIN_BATT % (default 7); the watchdog then freezes work until AC.
# Launch: nohup caffeinate -is ~/.cache/pfraw-wt/wt-a7/scripts/a7_autopilot.sh > runs/a7/autopilot.out 2>&1 &
set -u
C=${A7_CODE:-$HOME/.cache/pfraw-wt/wt-a7}
P=$HOME/Project-Free-Robot-Agent-World
R=$P/runs/a7
PY=$P/.venv/bin/python
MIN_BATT=${A7_MIN_BATT:-7}
export PYTHONPATH=$C/src
cd $P; mkdir -p $R
log() { echo "$(date -u +%T) $*" >> $R/progress.log; }
batt_ok() { local b=$(pmset -g batt); [[ $b == *"AC Power"* ]] && return 0
  local pct=$(echo "$b" | grep -Eo '[0-9]+%' | head -1 | tr -d %); (( ${pct:-0} >= MIN_BATT )); }
on_ac() { until batt_ok; do log "waiting: battery below ${MIN_BATT}% and unplugged"; sleep 120; done; }
[[ -n $(pgrep -f "power_watchdog.sh.*a7_autopilot") ]] || nohup $C/scripts/power_watchdog.sh \
    $R/progress.log $MIN_BATT a7_autopilot.sh > $R/watchdog.out 2>&1 &
echo "autopilot code $(git -C $C rev-parse HEAD) start $(date -u +%FT%TZ) $(pmset -g batt | head -1)" >> $R/PROVENANCE.txt

train() {  # cell world seed [extra flags]
  local cell=$1 world=$2 seed=$3; shift 3
  local out=$R/$cell
  if [[ -f $out/metrics.json ]] && $PY -c "import json,sys;h=json.load(open('$out/metrics.json')).get('history',[]);sys.exit(0 if len(h)>=200 else 1)"; then return; fi
  on_ac; log "train $cell"; rm -rf $out
  $PY -m pseudomarble.models.train --data data/$world --epochs 200 --lr 2e-4 --batch-size 16 \
      --seed $seed --out $out "$@" > $out.log 2>&1 || log "FAIL train $cell"
}
measure() {  # report world glob
  [[ -f $R/$1.json ]] && return
  log "measure $1"
  $PY $C/scripts/crossview_measure.py --data data/$2 --runs ${~3} --out $R/$1.json \
      > $R/measure_$1.log 2>&1 || log "FAIL measure $1"
}

# 1. the decisive comparison first: loud joint and behaviour-only, alternating by seed
for K in $(seq 0 21); do
  train U-loud_s$((20 + K)) pm_a6u_loud_cyR1 $((20 + K))
  train B-loud_p$K pm_a6u_loud_cyR1 $((20 + K)) --render-weight 0
done
# 2. g2 (co-reported), then ctrl and base (the instrument must read zero there)
for spec in "g2 5" "ctrl 3" "base 3"; do set -- ${=spec}; A=$1; N=$2
  for K in $(seq 0 $((N - 1))); do
    train U-${A}_s$((20 + K)) pm_a6u_${A}_cyR1 $((20 + K))
    train B-${A}_p$K pm_a6u_${A}_cyR1 $((20 + K)) --render-weight 0
  done
done
# 3. one render-only reference per world (F28's stitched disjoint cell)
for A in loud g2 ctrl base; do
  train R-${A}_p0 pm_a6u_${A}_cyR1 20 --behavior-weight 0 --essence-weight 0
done

# 4. measure, then grade
for A in ctrl base g2 loud; do
  measure U-$A pm_a6u_${A}_cyR1 "$R/U-${A}_s*(/)"
  measure B-$A pm_a6u_${A}_cyR1 "$R/B-${A}_p*(/)"
  measure R-$A pm_a6u_${A}_cyR1 "$R/R-${A}_p*(/)"
done
if [[ ! -f $R/unity/f29.json ]]; then
  log "unity measure"
  PYTHONPATH=$C/src:$C/scripts $PY $C/scripts/a7_unity.py --root $R --out-dir $R/unity \
      > $R/unity_measure.log 2>&1 || log "FAIL unity measure"
fi
PYTHONPATH=$C/scripts $PY $C/scripts/a7_verdicts.py --root $R --out $R/verdicts.json \
    > $R/verdicts.txt 2>&1 || log "FAIL grade"
PYTHONPATH=$C/scripts $PY $C/scripts/f28_verdicts.py --report $R/unity/f28.json \
    > $R/unity/f28.txt 2>&1 || log "FAIL f28"
PYTHONPATH=$C/scripts $PY $C/scripts/a7_f29_footnote.py $R/unity/f29.json \
    > $R/unity/f29_footnote.txt 2>&1 || log "FAIL f29 footnote"
echo "done $(date -u +%FT%TZ)" >> $R/PROVENANCE.txt
log "DONE"
