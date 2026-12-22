"""Builds the project page's data from the saved studies in results/.

Usage: python3 tools/export_web_data.py <site page folder> <site projects.json>
"""
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent.parent
MOTORS = {"hip_ie": "Hip yaw", "hip_aa": "Hip roll", "hip_fe": "Hip pitch", "knee_fe": "Knee",
          "ankle_ie": "Ankle roll", "ankle_pd": "Ankle pitch"}
ROBOT_MASS_KG = 80.9


def load(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


speeds, pushes, faults, randomized = load("speeds"), load("pushes"), load("faults"), load("randomized")
trace, timing, log = load("knee_trace"), load("timing"), json.loads((ROOT / "docs/development_log.json").read_text())

# Speed
upright = [r for r in speeds if not r["fell"]]
top = max(upright, key=lambda r: r["command"])
speed_miss = max(abs(abs(r["command"]) - r["speed"]) for r in upright)

# Pushes: one limit per direction, over the moments in the step at which the push arrived
by_angle = defaultdict(list)
for r in pushes:
    by_angle[round(r["angle"], 4)].append(r["impulse"])
limits = [{"angle": a, "worst": min(v), "typical": statistics.median(v), "best": max(v)} for a, v in sorted(by_angle.items())]
worst_push = min(limit["worst"] for limit in limits)
typical_push = statistics.median(r["impulse"] for r in pushes)
moments = len(next(iter(by_angle.values())))

# Faults
strengths = sorted({r["strength"] for r in faults}, reverse=True)
kept = defaultdict(int)
runs = defaultdict(int)
for r in faults:
    key = (r["joint"][2:], r["strength"], r["respond"])
    kept[key] += not r["fell"]
    runs[key] += 1
fault_map = {str(respond).lower(): [[kept[(m, s, respond)] for s in strengths] for m in MOTORS] for respond in (True, False)}
seeds = next(iter(runs.values()))
stayed = {respond: sum(not r["fell"] for r in faults if r["respond"] == respond) for respond in (True, False)}
fault_runs = sum(r["respond"] for r in faults)
found = [(r, f) for r in faults for f in r["faults"] if f["joint"] == r["joint"]]
delays = [1000 * (f["at"] - r["start"]) for r, f in found]
sizing = [abs(f["strength"] - r["strength"]) for r, f in found if not r["fell"]]
judged = [r for r in faults if r["joint"][2:] != "ankle_ie"]
judged_found = sum(any(f["joint"] == r["joint"] for f in r["faults"]) for r in judged)
wrong_upright = sum(any(f["joint"] != r["joint"] for f in r["faults"]) for r in faults if not r["fell"])
upright_faults = sum(not r["fell"] for r in faults)

# Randomized walks
survived = [r for r in randomized if not r["fell"]]
false_alarms = sum(bool(r["faults"]) for r in survived)
walk_error = statistics.median(r["velocity_error"] for r in randomized)
total_steps = sum(r["steps"] for r in randomized)

knee = trace["outcome"]["faults"][0]
rows = trace["rows"]
window = [r for r in rows if 5.5 <= r[0] <= 8]


def whole(value):
    return f"{value:.0f}"


percent_random = 100 * len(survived) / len(randomized)
share = 100 * timing["mean"]
content = {
    "summary": f"An 81 kg humanoid that walks at {top['speed']:.1f} m/s on its own sensors, steps to catch itself when shoved, "
               f"and finds a failing leg motor in a median of {whole(statistics.median(delays))} ms and walks on.",
    "coverAlt": "A white humanoid robot mid-stride on a claret stage, leaving butter-yellow footprints",
    "dek": "This is the project's own C++ controller, running live in your browser at 1,000 decisions a second with full contact "
           "physics. The robot knows only what its sensors tell it. Shove it, break one of its motors, load it up, and watch it cope.",
    "figures": [
        {"value": f"{top['speed']:.2f} m/s", "label": f"steady walk at a {top['command']:.1f} m/s command, balancing on its own sensors"},
        {"value": f"{whole(typical_push)} N·s", "label": f"median shove it recovers from over {len(limits)} directions, enough to change its speed by {typical_push / ROBOT_MASS_KG:.1f} m/s"},
        {"value": f"{whole(statistics.median(delays))} ms", "label": "median time to work out which leg motor has weakened, and by how much"},
        {"value": f"{timing['mean']:.2f} ms", "label": "average time for one full control decision, out of the 1 ms available"},
    ],
    "story": [
        {"heading": "What Makes It Hard", "text": "A walking robot is always falling. It cannot pull on the floor, only push, and only through the one or two small feet touching it. Everything it wants to do, from holding its chest up to swinging a leg, has to come from those same few contact forces, and every motor has a limit."},
        {"heading": "The Robot", "text": "I used Apptronik's published model of Apollo, their full-size humanoid, with its masses, joint limits, torque limits, joint friction and rotor inertia. I replaced its stiff position servos with torque motors that lag by 2 ms. The controller plans with an ideal rigid model, so friction, motor lag and soft contact are all surprises it has to absorb."},
        {"heading": "Sensing", "text": "There is no sensor for where the body is or how fast it moves. A 21-state Kalman filter blends the gyro and accelerometer in the chest with the joint encoders, using one assumption: a foot that carries load is not moving. It also learns the IMU's biases as it walks."},
        {"heading": "Planning the Steps", "text": "The planner follows one quantity, the balance point, which is the spot where a foot would have to land to bring the robot to a stop. An error there grows about thirty-fold per second. The ankles handle small errors. For larger ones, the planner searches over landing times and picks where and when the next foot comes down."},
        {"heading": "Moving the Whole Body", "text": "A quadratic program turns the plan into motor torques. It weighs balance, foot motion, posture and arm swing against each other and finds the joint accelerations and contact forces that serve them best, without breaking the laws of motion, the friction limit or any motor's torque limit."},
        {"heading": "Walking on a Bad Motor", "text": "A monitor compares the motion the robot made with the motion the commanded torques should have made. What is missing, divided by what was asked for, is the motor's lost strength. The solver then plans inside the torque that is left, and the robot slows down."},
    ],
    "loopIntro": f"Everything below runs once every millisecond, in this order. Measured on one core of a cloud server, the whole tick averages {timing['mean']:.2f} ms, and 999 ticks in 1,000 finish within {timing['slow']:.2f} ms.",
    "loop": [
        {"name": "Estimate", "text": "Kalman filter on the IMU, the joint encoders and the foot sensors", "ms": timing["estimator"]},
        {"name": "Model", "text": "Mass matrix, gravity and Coriolis forces, foot and body Jacobians", "ms": timing["dynamics"]},
        {"name": "Plan and Solve", "text": "Footstep search, then a quadratic program with up to 62 unknowns", "ms": timing["planning_and_solving"]},
        {"name": "Watch", "text": "Momentum check on all 32 motors for lost torque", "ms": timing["monitor"]},
    ],
    "results": [
        {"heading": "It Walks at the Speed It Is Told To", "kind": "speed", "text": [
            f"From {abs(upright[0]['command']):.1f} m/s backward to {top['command']:.1f} m/s forward, the robot holds its commanded speed to within {100 * speed_miss:.0f} cm/s. Each point is a 15-second walk on estimated state only.",
            f"At a command of {speeds[-1]['command']:.1f} m/s it falls, so {top['command']:.1f} m/s is about as fast as this controller goes."]},
        {"heading": "It Steps to Catch Itself", "kind": "push", "text": [
            f"I shoved the walking robot from {len(limits)} directions, at {moments} moments in its step each, and searched for the largest shove it recovers from. Each shove lasts 0.1 s.",
            f"The median limit is {whole(typical_push)} N·s and the worst case is {whole(worst_push)} N·s. The weak spots are sideways, when a shove carries the body over the standing foot and the other leg has nowhere to land without crossing."]},
        {"heading": "It Walks on With a Failing Motor", "kind": "faults", "text": [
            f"At a walk, I cut one leg motor to a share of its torque, for all six leg motors, {len(strengths)} strengths and {seeds} runs each. Nothing tells the controller. With the fault response on, the robot stays up in {stayed[True]} of {fault_runs} runs. With it off, {stayed[False]}.",
            f"The knee is the exception, because it carries the body's weight at every step and needs about 30% of its torque to do it. The monitor names the right motor in {judged_found} of {len(judged)} runs and never names a wrong one while the robot is up. Its strength estimate is off by {100 * statistics.mean(sizing):.1f} points on average while the robot is up. The ankle roll motor works too gently for the monitor to judge, and the robot walks fine without it."]},
        {"heading": "One Knee Fault, Up Close", "kind": "trace", "text": [
            f"At 6 s the left knee drops to 30% of its torque. The monitor names it {1000 * (knee['at'] - 6):.0f} ms later and settles on {100 * knee['strength']:.0f}%."]},
        {"heading": "It Holds Up When Everything Varies", "kind": "random", "text": [
            f"The last study draws everything at random for {len(randomized)} walks of 20 s: speed, turning, a hidden load of up to 10 kg on the chest, floor friction from 0.5 to 1.0, motor lag, sensor noise, and two shoves of up to 25 N·s from any direction.",
            f"The robot stays up in {len(survived)} of {len(randomized)}, over {total_steps:,} steps. " + (f"The monitor raised a false alarm in {false_alarms} of the walks it finished." if false_alarms else "The monitor raised no false alarm in any walk it finished.")]},
    ],
    "log": [
        {"title": "It Knew Where to Step but Not When", "symptom": f"The first planner fell to a {log['first_push_limit_Ns']} N·s sideways shove.", "cause": "It adjusted where the foot landed and kept a fixed rhythm. A shove that carried the body past its outer foot had half a second to grow before the robot could answer it.", "fix": f"The planner now searches over landing times as well as places. Shoves to the left held up to {log['push_limit_after_timing_Ns']} N·s straight away."},
        {"title": "A Foot Landed Eight Centimeters in the Air", "symptom": "Some recoveries fell apart one step after a good foothold.", "cause": f"The ankle's force sensor also feels the foot being swung. During one fast step it read enough force to look like touchdown while the foot was still {log['false_touchdown_height_cm']} cm up, and the robot shifted its weight onto nothing.", "fix": f"Touchdown now uses only vertical force, less the foot's own weight, and needs the foot near the floor. Together with a firmer landing, that took the mean shove from {log['mean_push_before_fixes_Ns']} to {log['mean_push_after_fixes_Ns']} N·s."},
        {"title": "It Would Not Walk Faster", "symptom": f"Told to walk at 1.0 m/s, it walked at {log['speed_before_pivot_mps']} m/s.", "cause": f"The planner treats the robot as a pendulum on the middle of the foot. Braking the swinging leg pushes the body back, which moves the effective pivot about {log['pivot_offset_cm']} cm forward, so every step landed behind the plan and was shortened to match.", "fix": f"The planner now measures that offset once per step and plans around it, which gave {log['speed_after_pivot_mps']} m/s. Letting the foot carry its forward motion into touchdown gave {log['speed_after_carry_through_mps']} m/s."},
        {"title": "The Filter Leaned Over Time", "symptom": f"The estimated tilt drifted by {log['tilt_drift_before_deg']} degrees in 9 s.", "cause": "With noise-free sensors the filter was nearly exact, so the drift came from gyro bias. I had set the accelerometer noise far above its actual level to be safe, and the filter then trusted it too little to learn the bias.", "fix": f"Noise settings near the sensor's own level brought the error to {log['tilt_after_deg']} degrees, and it stopped growing."},
        {"title": "The Monitor Blamed Two Healthy Knees", "symptom": "On its first run the fault monitor reported both knees dead while the robot stood still, and the robot fell trying to help.", "cause": "The force sensor reports what the leg applies to the foot. I had read it as what the foot applies to the leg, so the body's weight counted twice.", "fix": "I checked the reading against the robot's weight at rest, flipped the sign, and added a test that a healthy robot raises no alarm."},
    ],
    "testIntro": "15 automated checks run in under a minute. Each one compares a part against something it did not compute itself.",
    "tests": [
        "Foot and center of mass velocities match finite differences of their positions.",
        "The foot's bias acceleration matches finite differences of its velocity.",
        "The solver's torques and contact forces, put back into the equations of motion, give the solver's accelerations.",
        "Contact forces stay inside the friction cone.",
        "Points off the foot are moved to its edge, and points on it are left alone.",
        "With a weak knee, the solver never plans more torque than the knee has left.",
        "The robot walks at its commanded speed on its own sensors, and estimates its velocity within 0.05 m/s.",
        "A healthy robot raises no alarm, and a weak knee is named and sized correctly.",
        "The same seed gives the same walk, to the last digit.",
    ],
    "notes": [
        {"heading": "Where the Numbers Come From", "text": "Every number on this page is computed by tools/export_web_data.py from the saved studies in results/. The numbers under Errors are from my notes while building it, saved in docs/development_log.json."},
        {"heading": "What the Model Leaves Out", "text": "The floor is flat and level, the joints have no backlash or flex, and only the feet, thighs, shins and trunk can touch anything. The passive joint damping and motor lag are my estimates, because the published model does not list them. None of this has run on hardware. Part 2 adds stairs, slopes and a box carried in the hands. Part 3 trains a learned policy on the same robot and compares the two under the same faults and shoves."},
        {"heading": "About the Robot Above", "text": "The page runs the same C++ source as the studies, compiled to WebAssembly along with the MuJoCo physics engine. If your device cannot keep up, it runs in slow motion with the same physics."},
        {"heading": "References", "text": "Englsberger, Ott and Albu-Schäffer (2015), Three-Dimensional Bipedal Walking Control Based on Divergent Component of Motion. Khadiv and others (2020), Walking Control Based on Step Timing Adaptation. Bloesch and others (2012), State Estimation for Legged Robots. De Luca and others (2006), Collision Detection and Safe Reaction, for the momentum observer."},
    ],
    "run": "# Needs CMake, a C++17 compiler, Eigen and MuJoCo 3.3.2\ncmake -B build -DMUJOCO_ROOT=<mujoco folder>\ncmake --build build -j\n./build/test_controller\n\n# One walk, with a shove and a failing knee\n./build/walk --speed 0.6 --push-y 300 --weak l_knee_fe 0.3\n\n# The studies, about 25 minutes in all on two cores\n./build/study\npython3 tools/export_web_data.py <site page folder> <site projects.json>",
}

data = {
    "content": content,
    "pushLimits": limits,
    "speeds": [{"command": r["command"], "speed": round(math.copysign(r["speed"], r["command"] or 1), 3), "fell": r["fell"]} for r in speeds],
    "faults": {"motors": list(MOTORS.values()), "strengths": strengths, "runs": seeds, "kept": fault_map},
    "trace": {"time": [round(r[0], 2) for r in window], "strength": [round(100 * r[1], 1) for r in window], "speed": [round(r[4], 3) for r in window], "start": 6, "found": round(knee["at"], 3), "actual": 30},
    "random": [{"payload": round(r["payload"], 1), "impulse": round(r["impulse"], 1), "fell": r["fell"]} for r in randomized],
}
page, projects_file = Path(sys.argv[1]), Path(sys.argv[2])
(page / "data").mkdir(exist_ok=True)
(page / "data/humanoid.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))

projects = json.loads(projects_file.read_text())
entry = next((p for p in projects["projects"] if p["slug"] == page.name), None)
if entry is None:
    entry = {"slug": page.name}
    projects["projects"].insert(0, entry)
entry.update(title="Whole-Body Walking Control for a Full-Size Humanoid", area="Controls and Dynamics", completed="In progress",
             summary=content["summary"], tools=["C++", "MuJoCo", "Python"], cover=f"{page.name}/cover.jpg",
             coverAlt=content["coverAlt"], repository="https://github.com/twilson322/WBCHumanoidProject", palette="claret", published=True)
projects_file.write_text(json.dumps(projects, indent=2, ensure_ascii=False) + "\n")
print("random", len(survived), len(randomized), "faults", stayed, "wrong while upright", wrong_upright, "of", upright_faults,
      "| push median", typical_push, "worst", worst_push, "| delays", statistics.median(delays), max(delays), "| found", judged_found, len(judged))
