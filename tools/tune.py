"""Random local search over the controller's settings, scored by the tune program."""

import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
SETTINGS = {
    "w_com": 300,
    "w_waist": 0.225,
    "w_pelvis": 3,
    "w_yaw": 0.3,
    "w_swing": 5,
    "w_swing_height": 22.5,
    "w_swing_angle": 2,
    "w_arms": 0.5,
    "w_height": 8,
    "com_height": 0.84,
    "double_support": 0.1,
    "single_support": 0.47,
    "ankle_reserve_x": 0.03,
    "ankle_reserve_y": 0.004,
    "dcm_gain": 1.6,
    "rhythm_weight": 0.3,
    "swing_agility": 0.36,
    "quickest_swing": 0.28,
    "quickest_transfer": 0.05,
    "step_width": 0.23,
    "max_forward_step": 0.71,
    "clearance": 0.055,
    "forward_arrival": 1.15,
    "sideways_arrival": 0.92,
    "pivot_gain": 0.4,
    "min_width": 0.153,
}
LIMITS = {
    "com_height": (0.78, 0.87),
    "step_width": (0.2, 0.26),
    "min_width": (0.15, 0.2),
    "max_forward_step": (0.5, 0.8),
    "clearance": (0.045, 0.08),
    "forward_arrival": (1.0, 1.2),
    "sideways_arrival": (0.8, 1.05),
    "single_support": (0.38, 0.52),
    "double_support": (0.05, 0.14),
}


def score(settings):
    program = sys.argv[1] if len(sys.argv) > 1 else ROOT / "build/tune"
    out = subprocess.run(
        [program, *(f"{k}={v}" for k, v in settings.items())],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    result = json.loads(out.stdout)
    speed_penalty = sum(30 * abs(asked - got) + 30 * fell for asked, got, fell in result["walks"])
    impulses = result["impulse"]
    return sum(impulses) / len(impulses) + 0.5 * min(impulses) - speed_penalty, result


random.seed(11)
best = dict(SETTINGS)
best_score, result = score(best)
print(round(best_score, 1), result, flush=True)
for trial in range(int(sys.argv[2]) if len(sys.argv) > 2 else 60):
    candidate = dict(best)
    for name in random.sample(list(candidate), random.choice([1, 2, 3])):
        if name in LIMITS:
            low, high = LIMITS[name]
            candidate[name] = round(
                min(max(candidate[name] * random.uniform(0.9, 1.1), low), high), 4
            )
        else:
            candidate[name] = round(
                candidate[name] * random.choice([0.6, 0.75, 0.88, 1.14, 1.33, 1.6]), 4
            )
    new_score, result = score(candidate)
    if new_score > best_score:
        best, best_score = candidate, new_score
        print(trial, round(best_score, 1), json.dumps(best), result, flush=True)
print("done", flush=True)
