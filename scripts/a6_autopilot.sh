#!/bin/zsh
# A6 autopilot (docs/BUDGET_UNITY.md §9): Cycles renders -> training -> measure -> grade,
# with no session attached. Restartable (each step skips finished work); waits for AC.
# Launch:  nohup caffeinate -is ~/.cache/pfraw-wt/wt-a6/scripts/a6_autopilot.sh > runs/a6/autopilot.out 2>&1 &
# Progress: runs/a6/progress.log    Results: runs/a6/verdicts.txt, runs/a6/unity/*.txt
set -u
C=${A6_CODE:-$HOME/.cache/pfraw-wt/wt-a6}        # pinned worktree at the freeze commit
P=$HOME/Project-Free-Robot-Agent-World
R=$P/runs/a6
PY=$P/.venv/bin/python
BL=/Applications/Blender.app/Contents/MacOS/Blender
export PYTHONPATH=$C/src
cd $P
mkdir -p $R
log() { echo "$(date -u +%T) $*" >> $R/progress.log; }
MIN_BATT=${A6_MIN_BATT:-25}   # on battery, start new work only at or above this percent
batt_ok() { local b=$(pmset -g batt); [[ $b == *"AC Power"* ]] && return 0
  local pct=$(echo "$b" | grep -Eo '[0-9]+%' | head -1 | tr -d %); (( ${pct:-0} >= MIN_BATT )); }
on_ac() { until batt_ok; do log "waiting: battery below ${MIN_BATT}% and unplugged"; sleep 120; done; }
# mid-run pause: power_watchdog.sh freezes running work below MIN_BATT and resumes it on AC
[[ -n $(pgrep -f power_watchdog.sh) ]] || nohup $C/scripts/power_watchdog.sh $R/progress.log $MIN_BATT \
    > $R/watchdog.out 2>&1 &
echo "autopilot code $(git -C $C rev-parse HEAD) start $(date -u +%FT%TZ) $(pmset -g batt | head -1)" >> $R/PROVENANCE.txt

# 1. G-render: re-render 16 of A5's reused loud images; decoded pixels must match exactly
if [[ ! -f $R/render_check.json ]]; then
  on_ac; log "render check"
  $PY - <<EOF
import json
jobs = json.load(open("$P/runs/a5/loud_R1/jobs.json"))[:8192:512]
for j in jobs:
    j["ref"] = j["out"]
    j["out"] = j["out"].replace("$P/runs/a5/loud_R1", "$R/render_check")
json.dump(jobs, open("$R/render_check_jobs.json", "w"))
EOF
  $BL -b --factory-startup -P $C/scripts/a2_blender_render.py -- --jobs $R/render_check_jobs.json \
      --log $R/render_check_log.jsonl > $R/render_check_stdout.log 2>&1
  $PY - <<EOF
import json, os
import numpy as np
from PIL import Image
px = lambda p: np.asarray(Image.open(p).convert("RGB")) if os.path.exists(p) else None
jobs = json.load(open("$R/render_check_jobs.json"))
same = [px(j["out"]) is not None and np.array_equal(px(j["out"]), px(j["ref"])) for j in jobs]
json.dump({"pass": all(same), "n": len(same), "identical": sum(same),
           "method": "decoded RGB pixels"}, open("$R/render_check.json", "w"))
EOF
  log "render check $(cat $R/render_check.json)"
fi

# 2. Cycles R1 renders: the base / g2 ladder worlds and the four F29 holdouts
for W in pm_a6u_base pm_a6u_g2 pm_a6u_holdout_ctrl pm_a6u_holdout_base pm_a6u_holdout_g2 pm_a6u_holdout_loud; do
  [[ -d data/${W}_cyR1 ]] && continue
  REN=$R/render_$W; mkdir -p $REN
  [[ -f $REN/jobs.json ]] || $PY $C/scripts/a2_assemble_world.py jobs --source data/$W --arm R1 \
      --renders $REN --out $REN/jobs.json
  $PY - <<EOF
import json, os
jobs = json.load(open("$REN/jobs.json"))
json.dump([j for j in jobs if not (os.path.exists(j["out"]) and os.path.getsize(j["out"]) > 0)],
          open("$REN/jobs_pending.json", "w"))
EOF
  on_ac; log "render $W"
  $BL -b --factory-startup -P $C/scripts/a2_blender_render.py -- --jobs $REN/jobs_pending.json \
      --log $REN/headless_log.jsonl > $REN/headless_stdout.log 2>&1 || log "FAIL render $W"
  $PY $C/scripts/a2_assemble_world.py assemble --source data/$W --renders $REN \
      --dest data/${W}_cyR1 > $REN/assemble.log 2>&1 || { log "FAIL assemble $W"; exit 1; }
done
log "worlds ready"

train() {  # cell world seed epochs [extra trainer flags...]
  local cell=$1 world=$2 seed=$3 ep=$4; shift 4
  local out=$R/$cell
  if [[ -f $out/metrics.json ]] && $PY -c "import json,sys;h=json.load(open('$out/metrics.json')).get('history',[]);sys.exit(0 if len(h)>=$ep else 1)"; then return; fi
  on_ac; log "train $cell"
  rm -rf $out
  $PY -m pseudomarble.models.train --data data/$world --epochs $ep --lr 2e-4 --batch-size 16 \
      --seed $seed --out $out "$@" > $out.log 2>&1 || log "FAIL train $cell"
}
measure() {  # report-name world glob
  [[ -f $R/$1.json ]] && return
  log "measure $1"
  $PY $C/scripts/crossview_measure.py --data data/$2 --runs ${~3} --out $R/$1.json \
      > $R/measure_$1.log 2>&1 || log "FAIL measure $1"
}

# 3. primary: budget x data (Cycles, interior split) + renderer contrast + ctrl, by seed
for S in $(seq 10 19); do
  train P471e50_s$S pm_a5_loud_cyR1_L1 $S 50
  train P471e200_s$S pm_a5_loud_cyR1_L1 $S 200
  train P1876e50_s$S pm_a5_loud_cyR1_L3 $S 50
  train M471e200_s$S pm_a5_loud_L1 $S 200
  train P1876e200_s$S pm_a5_loud_cyR1_L3 $S 200
  train M1876e200_s$S pm_a5_loud_L3 $S 200
done
for S in $(seq 10 14); do train C471e200_s$S pm_f31fix_ctrl_cam_cyR1_int $S 200; done
# 4. unity ladder (Cycles, default split, 200 epochs): joint, behaviour-only, render-only
for A in ctrl base g2; do for S in 10 11 12; do train U-${A}_s$S pm_a6u_${A}_cyR1 $S 200; done; done
for S in $(seq 10 14); do train U-loud_s$S pm_a6u_loud_cyR1 $S 200; done
for A in ctrl base g2 loud; do for K in 0 1 2; do
  train B-${A}_p$K pm_a6u_${A}_cyR1 $((10 + K)) 200 --render-weight 0
  train R-${A}_p$K pm_a6u_${A}_cyR1 $((10 + K)) 200 --behavior-weight 0 --essence-weight 0
done; done
# 5. secondary: MuJoCo on the extrapolation corner (Cycles side is U-loud)
for S in $(seq 10 14); do train Mext_s$S pm_f31fix_loud_cam $S 200; done

# 6. measure
measure P471e50 pm_a5_loud_cyR1_L1 "$R/P471e50_s*(/)"
measure P471e200 pm_a5_loud_cyR1_L1 "$R/P471e200_s*(/)"
measure P1876e50 pm_a5_loud_cyR1_L3 "$R/P1876e50_s*(/)"
measure P1876e200 pm_a5_loud_cyR1_L3 "$R/P1876e200_s*(/)"
measure M471e200 pm_a5_loud_L1 "$R/M471e200_s*(/)"
measure M1876e200 pm_a5_loud_L3 "$R/M1876e200_s*(/)"
measure C471e200 pm_f31fix_ctrl_cam_cyR1_int "$R/C471e200_s*(/)"
for A in ctrl base g2 loud; do for K in U B R; do
  [[ $K == U ]] && G="$R/U-${A}_s*(/)" || G="$R/${K}-${A}_p*(/)"
  measure ${K}-$A pm_a6u_${A}_cyR1 "$G"
done; done
measure Mext pm_f31fix_loud_cam "$R/Mext_s*(/)"

# 7. grade: budget x data (A5 rules) and unity (F28 / F29 frozen scripts, unchanged)
$PY $C/scripts/a6_verdicts.py --root $R --out $R/verdicts.json > $R/verdicts.txt 2>&1 || log "FAIL grade"
if [[ ! -f $R/unity/f29_escaped.json ]]; then
  log "unity measure"
  PYTHONPATH=$C/src:$C/scripts $PY $C/scripts/a6_unity.py measure --root $R --out-dir $R/unity \
      > $R/unity_measure.log 2>&1 || log "FAIL unity measure"
fi
for S in all escaped; do
  $PY $C/scripts/f28_verdicts.py --report $R/unity/f28_$S.json > $R/unity/f28_$S.txt 2>&1 || log "FAIL f28 $S"
  $PY $C/scripts/f29_verdicts.py --report $R/unity/f29_$S.json > $R/unity/f29_$S.txt 2>&1 || log "FAIL f29 $S"
done
echo "done $(date -u +%FT%TZ)" >> $R/PROVENANCE.txt
log "DONE"
