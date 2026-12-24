"""A7 continuity footnote: F29's own frozen verdict logic (scripts/f29_verdicts.py,
unchanged) run on A7's report, with TRAIN_GAIN_JOINT set to A7's own joint gains
(the registered benchmark fix). Reported as a footnote only (docs/UNITY_REFLIGHT.md §5).

    python scripts/a7_f29_footnote.py runs/a7/unity/f29.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import f29_verdicts as V  # noqa: E402

report = sys.argv[1]
V.TRAIN_GAIN_JOINT = json.load(open(report))["meta"]["a7_train_gain_joint"]
sys.argv = ["f29_verdicts.py", "--report", report]
V.main()
