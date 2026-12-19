#!/bin/zsh
# A5 autopilot (docs/DATA_SCALING.md §9). Runs every step from Cycles rendering to the
# verdict with no session attached; restartable (each step skips finished work).
# Launch from anywhere:  nohup caffeinate -is scripts/a5_autopilot.sh > runs/a5/autopilot.out 2>&1 &
# Progress: runs/a5/progress.log   Result: runs/a5/verdicts.txt
set -u
C=${A5_CODE:-$HOME/.cache/pfraw-wt/wt-a5}        # pinned worktree at the freeze commit
P=$HOME/Project-Free-Robot-Agent-World
R=$P/runs/a5
PY=$P/.venv/bin/python
BL=/Applications/Blender.app/Contents/MacOS/Blender
export PYTHONPATH=$C/src
cd $P
mkdir -p $R
log() { echo "$(date -u +%T) $*" >> $R/progress.log; }
on_ac() { until pmset -g batt | head -1 | grep -q "AC Power"; do log "waiting for AC"; sleep 120; done; }
echo "autopilot code $(git -C $C rev-parse HEAD) start $(date -u +%FT%TZ) $(pmset -g batt | head -1)" >> $R/PROVENANCE.txt

# 1. Cycles R1 renders for the 2048-scene loud world: reuse A2's renders for scenes 0-511
REN=$R/loud_R1
mkdir -p $REN
[[ -f $REN/jobs.json ]] || $PY $C/scripts/a2_assemble_world.py jobs --source data/pm_a5_loud_2048 \
    --arm R1 --renders $REN --out $REN/jobs.json
$PY - <<EOF
import json, os
for e in json.load(open("$P/data/pm_f31fix_loud_cam/manifest.json"))["scenes"]:
    link, target = "$REN/" + e["scene_id"], "$P/runs/a2/loud_cam_R1/" + e["scene_id"]
    if not os.path.lexists(link):
        os.symlink(target, link)
EOF
# 1a. G-render: re-render 16 of the reused images (every 512th job of scenes 0-511) and compare
if [[ ! -f $R/render_check.json ]]; then
  on_ac; log "render check"
  $PY - <<EOF
import json, os
jobs = json.load(open("$REN/jobs.json"))[:8192:512]
for j in jobs:
    j["ref"] = j["out"]
    j["out"] = j["out"].replace("$REN", "$R/render_check")
json.dump(jobs, open("$R/render_check_jobs.json", "w"))
EOF
  $BL -b --factory-startup -P $C/scripts/a2_blender_render.py -- --jobs $R/render_check_jobs.json \
      --log $R/render_check_log.jsonl > $R/render_check_stdout.log 2>&1
  $PY - <<EOF
import hashlib, json, os
import numpy as np
from PIL import Image
# decoded pixels, A2's G-repro method: PNG tEXt metadata (Date, render timings) always differs
px = lambda p: np.asarray(Image.open(p).convert("RGB")) if os.path.exists(p) else None
jobs = json.load(open("$R/render_check_jobs.json"))
same = [px(j["out"]) is not None and np.array_equal(px(j["out"]), px(j["ref"])) for j in jobs]
json.dump({"pass": all(same), "n": len(same), "identical": sum(same)}, open("$R/render_check.json", "w"))
EOF
  log "render check $(cat $R/render_check.json)"
fi
# 1b. render the missing images (restartable: recomputed each time)
$PY - <<EOF
import json, os
jobs = json.load(open("$REN/jobs.json"))
todo = [j for j in jobs if not (os.path.exists(j["out"]) and os.path.getsize(j["out"]) > 0)]
json.dump(todo, open("$REN/jobs_pending.json", "w"))
print(len(todo))
EOF
N=$($PY -c "import json;print(len(json.load(open('$REN/jobs_pending.json'))))")
if (( N > 0 )); then
  on_ac; log "render $N"
  $BL -b --factory-startup -P $C/scripts/a2_blender_render.py -- --jobs $REN/jobs_pending.json \
      --log $REN/headless_log.jsonl > $REN/headless_stdout.log 2>&1 || log "FAIL render"
fi
# 1c. assemble (refuses missing or mis-sized renders) and build the Cycles levels
[[ -d data/pm_a5_loud_2048_cyR1 ]] || $PY $C/scripts/a2_assemble_world.py assemble \
    --source data/pm_a5_loud_2048 --renders $REN --dest data/pm_a5_loud_2048_cyR1 \
    > $R/assemble.log 2>&1 || { log "FAIL assemble"; exit 1; }
for L in "L1 512" "L2 1024" "L3 2048"; do set -- ${=L}
  [[ -d data/pm_a5_loud_cyR1_$1 ]] || $PY $C/scripts/a5_subset_world.py \
      --source data/pm_a5_loud_2048_cyR1 --dest data/pm_a5_loud_cyR1_$1 --max-index $2 >> $R/levels.log
  [[ -d data/pm_a5_loud_$1 ]] || $PY $C/scripts/a5_subset_world.py \
      --source data/pm_a5_loud_2048 --dest data/pm_a5_loud_$1 --max-index $2 >> $R/levels.log
done
[[ -d data/pm_a5_ctrl_L3 ]] || $PY $C/scripts/a5_subset_world.py --source data/pm_a5_ctrl_2048 \
    --dest data/pm_a5_ctrl_L3 --max-index 2048 >> $R/levels.log
log "worlds ready"

train() {  # cell world seed
  local out=$R/$1_s$3
  if [[ -f $out/metrics.json ]] && $PY -c "import json,sys;h=json.load(open('$out/metrics.json')).get('history',[]);sys.exit(0 if len(h)>=50 else 1)"; then return; fi
  on_ac; log "train $1 s$3"
  rm -rf $out
  $PY -m pseudomarble.models.train --data data/$2 --epochs 50 --lr 2e-4 --batch-size 16 \
      --seed $3 --out $out > $out.log 2>&1 || log "FAIL train $1 s$3"
}
measure() {  # cell world
  [[ -f $R/$1.json ]] && return
  log "measure $1"
  $PY $C/scripts/crossview_measure.py --data data/$2 --runs $R/$1_s*(/) --out $R/$1.json \
      > $R/measure_$1.log 2>&1 || log "FAIL measure $1"
}

# 2. reuse check: L1 is A4's world; seed 0 must reproduce A4's T-mj s0 bit for bit
if [[ ! -f $R/reuse_check.json ]]; then
  train reuse_mj_L1 pm_a5_loud_L1 0
  measure reuse_mj_L1 pm_a5_loud_L1
  $PY - <<EOF
import json
a = list(json.load(open("$R/reuse_mj_L1.json"))["runs"].values())[0]
b = [v for k, v in json.load(open("$P/runs/a4/loud_cam_int.json"))["runs"].items() if k.endswith("_s0")][0]
keys = ("friction_nested", "log_density_nested", "heldout_gain", "latent_pr")
json.dump({"pass": all(a[k] == b[k] for k in keys), "a": {k: a[k] for k in keys},
           "b": {k: b[k] for k in keys}}, open("$R/reuse_check.json", "w"), indent=1)
EOF
  log "reuse check $(head -c 20 $R/reuse_check.json)"
fi
REUSE=$($PY -c "import json;print(int(json.load(open('$R/reuse_check.json'))['pass']))")
REUSE=${REUSE:-0}

# 3. training: interleaved by seed so a partial run stays balanced
for S in $(seq 0 9); do
  train mj_L2 pm_a5_loud_L2 $S; train cy_L2 pm_a5_loud_cyR1_L2 $S
  train mj_L3 pm_a5_loud_L3 $S; train cy_L3 pm_a5_loud_cyR1_L3 $S
done
for S in $(seq 0 4); do train ctrl_L3 pm_a5_ctrl_L3 $S; done
if (( REUSE == 0 )); then
  log "reuse failed: training L1 fresh"
  for S in $(seq 0 9); do train mj_L1 pm_a5_loud_L1 $S; train cy_L1 pm_a5_loud_cyR1_L1 $S; done
fi

# 4. measure (L1 from A4's reports, seeds 0-9, when reuse passed)
if (( REUSE == 1 )); then
  for pair in "mj_L1 loud_cam_int" "cy_L1 loud_cam_cyR1_int"; do set -- ${=pair}
    [[ -f $R/$1.json ]] || $PY - <<EOF
import json, re
rep = json.load(open("$P/runs/a4/$2.json"))
rep["runs"] = {k: v for k, v in rep["runs"].items() if int(re.search(r"_s(\d+)$", k).group(1)) <= 9}
rep["a5_note"] = "A4 runs, seeds 0-9 (reuse_check passed)"
json.dump(rep, open("$R/$1.json", "w"))
EOF
  done
else
  measure mj_L1 pm_a5_loud_L1; measure cy_L1 pm_a5_loud_cyR1_L1
fi
measure mj_L2 pm_a5_loud_L2; measure cy_L2 pm_a5_loud_cyR1_L2
measure mj_L3 pm_a5_loud_L3; measure cy_L3 pm_a5_loud_cyR1_L3
measure ctrl_L3 pm_a5_ctrl_L3

# 5. grade (frozen rules)
$PY $C/scripts/a5_verdicts.py --root $R --out $R/verdicts.json > $R/verdicts.txt 2>&1 || log "FAIL grade"
echo "done $(date -u +%FT%TZ)" >> $R/PROVENANCE.txt
log "DONE"
