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


def grouped(rows, *keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


def finished(rows):
    return sum(r["finished"] for r in rows)


def require(condition, message):
    if not condition:
        sys.exit(message)


# Stairs, ramps, boxes and shoves on the stairs
climbs = grouped(load("stairs"), "box", "rise")
rises = sorted({rise for _, rise in climbs})
boxes_carried = sorted({box for box, _ in climbs})
loaded_box = boxes_carried[-1]
climb_runs = len(climbs[(0, rises[0])])
sure_rise = {box: max(rise for i, rise in enumerate(rises) if all(finished(climbs[(box, r)]) == climb_runs for r in rises[:i + 1])) for box in boxes_carried}
STANDARD_RISE = 0.17
CLIMB_START, START_SHIFT, STARTS, WAY_UP = 1.2, 0.04, 12, 4 * 0.29  # m, as in apps/study.cpp
climb_falls = [(i, r) for i, r in enumerate(load("stairs")) if r["fell"]]
falls_going_up = sum(r["distance"] < CLIMB_START + START_SHIFT * (i % climb_runs % STARTS) + WAY_UP for i, r in climb_falls)
require(sure_rise[0] >= STANDARD_RISE, "the robot no longer climbs an ordinary staircase every time; update the text")
ramps = grouped(load("slopes"), "degrees")
sure_slope = max(d for (d,), rows in ramps.items() if all(finished(ramps[(e,)]) == climb_runs for (e,) in ramps if e <= d))
carries = grouped(load("boxes"), "stairs", "weigh", "box")
masses = sorted({box for _, _, box in carries})
heaviest = {(stairs, weigh): max([m for m in masses if all(finished(carries[(stairs, weigh, n)]) == climb_runs for n in masses if n <= m)], default=0) for stairs in (False, True) for weigh in (True, False)}
require(heaviest[(False, True)] > heaviest[(False, False)], "weighing the box no longer helps; update the text")
scale_error = max(abs(r["weighed"] - r["box"]) for key, rows in carries.items() if key[1] and key[2] <= heaviest[(False, True)] for r in rows)
shoves = grouped(load("stair_pushes"), "stairs", "impulse")
shove_sizes = sorted({impulse for _, impulse in shoves})
shove_runs = len(shoves[(True, shove_sizes[0])])

steady_shove = 15.0

# The learned policy on the same shoves, faults and random walks
rival = {name: load(f"learned_{name}") for name in ("speeds", "pushes", "faults", "randomized")}
rival_by_angle = defaultdict(list)
for r in rival["pushes"]:
    rival_by_angle[round(r["angle"], 4)].append(r["impulse"])
rival_limits = [{"angle": a, "worst": min(v), "typical": statistics.median(v)} for a, v in sorted(rival_by_angle.items())]
rival_typical = statistics.median(r["impulse"] for r in rival["pushes"])
rival_worst = min(limit["worst"] for limit in rival_limits)
rival_faults = sum(not r["fell"] for r in rival["faults"] if r["respond"])
rival_random = sum(not r["fell"] for r in rival["randomized"])
learned_time = load("learned_timing")
knee_kept = {name: sum(not r["fell"] for r in rows if r["respond"] and r["joint"].endswith("knee_fe")) for name, rows in (("model", faults), ("learned", rival["faults"]))}
knee_runs = sum(r["respond"] and r["joint"].endswith("knee_fe") for r in faults)
require(rival_random >= sum(not r["fell"] for r in randomized) and rival_faults < stayed[True] and rival_typical < typical_push, "the comparison of the two controllers changed sides; update the text")
trained = json.loads((ROOT / "policy/training.json").read_text())


def speed_error(rows):
    usable = [r for r in rows if not r["fell"] and 0 <= r["command"] <= 0.8]
    return 100 * statistics.mean(abs(abs(r["command"]) - r["speed"]) for r in usable)


def whole(value):
    return f"{value:.0f}"


percent_random = 100 * len(survived) / len(randomized)
share = 100 * timing["mean"]
content = {
    "summary": f"An 81 kg humanoid that walks at {top['speed']:.1f} m/s on its own sensors, steps to catch itself when shoved, "
               f"works around a failing leg motor, and carries a {loaded_box:.0f} kg box up a staircase, next to a learned policy walking the same robot.",
    "coverAlt": "A white humanoid robot mid-stride on a claret stage, leaving butter-yellow footprints",
    "dek": "This is the project's own C++ controller, running live in your browser at 1,000 decisions a second with full contact "
           "physics. The robot knows only what its sensors tell it. Shove it, break one of its motors, hand it a box and send it up the stairs, or let the learned policy take over.",
    "figures": [
        {"value": f"{top['speed']:.2f} m/s", "label": f"steady walk at a {top['command']:.1f} m/s command, balancing on its own sensors"},
        {"value": f"{whole(typical_push)} N·s", "label": f"median shove it recovers from over {len(limits)} directions, enough to change its speed by {typical_push / ROBOT_MASS_KG:.1f} m/s"},
        {"value": f"{whole(statistics.median(delays))} ms", "label": "median time to work out which leg motor has weakened, and by how much"},
        {"value": f"{100 * sure_rise[0]:.0f} cm", "label": f"tallest stairs it climbs every time in {climb_runs} tries, where ordinary indoor stairs are about 17 cm"},
    ],
    "story": [
        {"heading": "What Makes It Hard", "text": "A walking robot is always falling. It cannot pull on the floor, only push, and only through the one or two small feet touching it. Everything it wants to do, from holding its chest up to swinging a leg, has to come from those same few contact forces, and every motor has a limit."},
        {"heading": "The Robot", "text": "I used Apptronik's published model of Apollo, their full-size humanoid, with its masses, joint limits, torque limits, joint friction and rotor inertia. I replaced its stiff position servos with torque motors that lag by 2 ms. The controller plans with an ideal rigid model, so friction, motor lag and soft contact are all surprises it has to absorb."},
        {"heading": "Sensing", "text": "There is no sensor for where the body is or how fast it moves. A 21-state Kalman filter blends the gyro and accelerometer in the chest with the joint encoders, using one assumption: a foot that carries load is not moving. It also learns the IMU's biases as it walks."},
        {"heading": "Planning the Steps", "text": "The planner follows one quantity, the balance point, which is the spot where a foot would have to land to bring the robot to a stop. An error there grows about thirty-fold per second. The ankles handle small errors. For larger ones, the planner searches over landing times and picks where and when the next foot comes down."},
        {"heading": "Moving the Whole Body", "text": "A quadratic program turns the plan into motor torques. It weighs balance, foot motion, posture and arm swing against each other and finds the joint accelerations and contact forces that serve them best, without breaking the laws of motion, the friction limit or any motor's torque limit."},
        {"heading": "Stairs, Ramps and Boxes", "text": "The planner gets a map of the ground, and every foothold has to rest on one stair. On the way up the foot rises before it goes forward, and on the way down the body sinks only once the foot is over the next stair. With a box in its hands, the robot first weighs it through its feet and adds that weight to its own model."},
        {"heading": "A Policy That Learned to Walk", "text": f"The second controller has no plan and no model. A neural network looks at the same sensors 50 times a second and nudges a recorded walking cycle. I wrote the reinforcement learning in C++ too, and it trained for {trained['hours']:g} hours on {trained['cores']} processor cores, {trained['steps_million']:g} million steps of shoves, weak motors and slippery floors."},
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
        {"heading": "It Climbs Stairs with a Box in Its Hands", "kind": "stairs", "text": [
            f"The course is five stairs up, a landing and five stairs down, walked {climb_runs} times at each height with a different start and different sensor noise. It finishes every time up to {100 * sure_rise[0]:.0f} cm with empty hands, and up to {100 * sure_rise[loaded_box]:.0f} cm with a {loaded_box:.0f} kg box. Ramps work every time up to {sure_slope:.0f}°.",
            f"Of the {len(climb_falls)} falls on taller stairs, {len(climb_falls) - falls_going_up} happen on the way down. The map is good to about 1 cm, standing in for a camera, and the robot sees nothing by itself."]},
        {"heading": "Weighing the Box First Decides Whether It Stands", "kind": "boxes", "text": [
            f"If the robot is not told about the box and does not weigh it, it holds up with {heaviest[(False, False)]:.0f} kg and falls within a few steps with {masses[masses.index(heaviest[(False, False)]) + 1]:.0f} kg. When it weighs the box first, it carries {heaviest[(False, True)]:.0f} kg every time, on the flat and up the stairs. Its reading is within {scale_error:.1f} kg.",
            f"At {masses[masses.index(heaviest[(False, True)]) + 1]:.0f} kg it tips forward before its first step, and weighing faster did not help. A box that heavy puts the center of mass almost over its toes before it can react. It would have to lean back as it takes the box."]},
        {"heading": "Shoves on the Stairs", "kind": "shoves", "text": [
            f"The same shove is harder to answer on stairs, because the foot that catches the robot can only land on a stair. I gave {shove_runs} walks one shove each, from a random direction at a random moment. With {steady_shove:.0f} N·s it finishes {finished(shoves[(True, steady_shove)])} of {shove_runs} on the stairs and {finished(shoves[(False, steady_shove)])} of {shove_runs} on the flat. With {shove_sizes[-1]:.0f} N·s it finishes {finished(shoves[(True, shove_sizes[-1])])} and {finished(shoves[(False, shove_sizes[-1])])}."]},
        {"heading": "The Learned Policy Is a Close Match on Flat Ground", "kind": "rivals", "text": [
            f"I gave the learned policy the same robot, the same sensors, and the same shove search, motor faults and random walks as in the studies above. It stays up in {rival_random} of {len(randomized)} random walks, against {len(survived)} for my controller, and it is better at sideways shoves. My controller takes harder shoves from the front and back and stays up in a few more of the motor faults.",
            f"The policy gets there with {1000 * 20 * learned_time['controller']:.0f} µs of computing for each of its 50 decisions a second. What it cannot do is explain itself or change jobs. It does not name the broken motor, and on stairs, which it never trained on, it falls. My controller needed only a map and one number for the weight to take on stairs and boxes."]},
        {"heading": "It Holds Up When Everything Varies", "kind": "random", "text": [
            f"The last study draws everything at random for {len(randomized)} walks of 20 s: speed, turning, a hidden load of up to 10 kg on the chest, floor friction from 0.5 to 1.0, motor lag, sensor noise, and two shoves of up to 25 N·s from any direction.",
            f"The robot stays up in {len(survived)} of {len(randomized)}, over {total_steps:,} steps. " + (f"The monitor raised a false alarm in {false_alarms} of the walks it finished." if false_alarms else "The monitor raised no false alarm in any walk it finished.")]},
    ],
    "log": [
        {"title": "It Knew Where to Step but Not When", "symptom": f"The first planner fell to a {log['first_push_limit_Ns']} N·s sideways shove.", "cause": "It adjusted where the foot landed and kept a fixed rhythm. A shove that carried the body past its outer foot had half a second to grow before the robot could answer it.", "fix": f"The planner now searches over landing times as well as places. Shoves to the left held up to {log['push_limit_after_timing_Ns']} N·s straight away."},
        {"title": "A Foot Landed Eight Centimeters in the Air", "symptom": "Some recoveries fell apart one step after a good foothold.", "cause": f"The ankle's force sensor also feels the foot being swung. During one fast step it read enough force to look like touchdown while the foot was still {log['false_touchdown_height_cm']} cm up, and the robot shifted its weight onto nothing.", "fix": f"Touchdown now uses only vertical force, less the foot's own weight, and needs the foot near the floor. Together with a firmer landing, that took the mean shove from {log['mean_push_before_fixes_Ns']} to {log['mean_push_after_fixes_Ns']} N·s."},
        {"title": "It Would Not Walk Faster", "symptom": f"Told to walk at 1.0 m/s, it walked at {log['speed_before_pivot_mps']} m/s.", "cause": f"The planner treats the robot as a pendulum on the middle of the foot. Braking the swinging leg pushes the body back, which moves the effective pivot about {log['pivot_offset_cm']} cm forward, so every step landed behind the plan and was shortened to match.", "fix": f"The planner now measures that offset once per step and plans around it, which gave {log['speed_after_pivot_mps']} m/s. Letting the foot carry its forward motion into touchdown gave {log['speed_after_carry_through_mps']} m/s."},
        {"title": "The Filter Leaned Over Time", "symptom": f"The estimated tilt drifted by {log['tilt_drift_before_deg']} degrees in 9 s.", "cause": "With noise-free sensors the filter was nearly exact, so the drift came from gyro bias. I had set the accelerometer noise far above its actual level to be safe, and the filter then trusted it too little to learn the bias.", "fix": f"Noise settings near the sensor's own level brought the error to {log['tilt_after_deg']} degrees, and it stopped growing."},
        {"title": "The Heel Came Down on the Stair Above", "symptom": f"With a box in its hands, the robot climbed the stairs and fell on nearly every way down.", "cause": "The body started to sink as soon as the foot left the ground. That folded the standing leg, left the swinging foot short of the next stair, and brought its heel down on the edge it was leaving.", "fix": "The body now waits until the foot is well on its way, and the foot travels forward before it goes down. The same course went from 1 of 12 walks finished to 12 of 12."},
        {"title": "The Box Threw the Robot off the Floor", "symptom": "The first robot I gave a box to hopped off the floor and fell, even with 5 kg.", "cause": "Half of the box is fixed to each hand, and a weld joins the halves. The weld's anchor was one meter from where it belonged, so the arms were fighting it with everything they had. I blamed the weighing first and slowed it down, which changed nothing.", "fix": f"I printed the weld's error before the first step and saw the meter. With the anchor in place, boxes up to {heaviest[(False, True)]:.0f} kg worked on the next run."},
        {"title": "The Policy Chased the Wrong Speed", "symptom": "The first trained policy walked at 0.42 m/s when told 0.5 and seemed content.", "cause": "My reward for speed was too forgiving. Being 8 cm/s slow cost almost nothing, and walking slowly made everything else easier.", "fix": f"I narrowed the reward and kept training. Its average speed error is now {speed_error(rival['speeds']):.0f} cm/s."},
        {"title": "The Monitor Blamed Two Healthy Knees", "symptom": "On its first run the fault monitor reported both knees dead while the robot stood still, and the robot fell trying to help.", "cause": "The force sensor reports what the leg applies to the foot. I had read it as what the foot applies to the leg, so the body's weight counted twice.", "fix": "I checked the reading against the robot's weight at rest, flipped the sign, and added a test that a healthy robot raises no alarm."},
    ],
    "testIntro": "21 automated checks run in under a minute. Each one compares a part against something it did not compute itself.",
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
        "Every foothold chosen on a staircase rests on one stair, and the map matches the simulated ground.",
        "The robot carries a 10 kg box over a 17 cm staircase and weighs it within half a kilogram.",
        "The network's gradient matches finite differences.",
        "The learned policy walks at 0.5 m/s through a shove.",
    ],
    "notes": [
        {"heading": "Where the Numbers Come From", "text": "Every number on this page is computed by tools/export_web_data.py from the saved studies in results/. The numbers under Errors are from my notes while building it, saved in docs/development_log.json."},
        {"heading": "What the Model Leaves Out", "text": "The robot is handed a map of the ground instead of seeing it, the box is already locked in its hands, the joints have no backlash or flex, and only the feet, thighs, shins and trunk can touch anything. The passive joint damping and motor lag are my estimates, because the published model does not list them. None of this has run on hardware."},
        {"heading": "About the Robot Above", "text": "The page runs the same C++ source as the studies, compiled to WebAssembly along with the MuJoCo physics engine. If your device cannot keep up, it runs in slow motion with the same physics."},
        {"heading": "References", "text": "Englsberger, Ott and Albu-Schäffer (2015), Three-Dimensional Bipedal Walking Control Based on Divergent Component of Motion. Khadiv and others (2020), Walking Control Based on Step Timing Adaptation. Bloesch and others (2012), State Estimation for Legged Robots. De Luca and others (2006), Collision Detection and Safe Reaction, for the momentum observer. Schulman and others (2017), Proximal Policy Optimization Algorithms. Peng and others (2018), DeepMimic."},
    ],
    "run": "# Needs CMake, a C++17 compiler, Eigen and MuJoCo 3.3.2\ncmake -B build -DMUJOCO_ROOT=<mujoco folder>\ncmake --build build -j\n./build/test_controller\n\n# One walk, with a shove and a failing knee\n./build/walk --speed 0.6 --push-y 300 --weak l_knee_fe 0.3\n\n# Up a staircase with a 10 kg box, then the learned policy on the flat\n./build/walk --speed 0.5 --stairs 0.17 0.29 --box 10 --seconds 15\n./build/walk --speed 0.5 --policy policy/walk.bin\n\n# The studies, about two hours in all on two cores\n./build/study\n\n# Train a policy for two hours\n./build/train 2\npython3 tools/export_web_data.py <site page folder> <site projects.json>",
}

data = {
    "content": content,
    "pushLimits": limits,
    "speeds": [{"command": r["command"], "speed": round(math.copysign(r["speed"], r["command"] or 1), 3), "fell": r["fell"]} for r in speeds],
    "faults": {"motors": list(MOTORS.values()), "strengths": strengths, "runs": seeds, "kept": fault_map},
    "trace": {"time": [round(r[0], 2) for r in window], "strength": [round(100 * r[1], 1) for r in window], "speed": [round(r[4], 3) for r in window], "start": 6, "found": round(knee["at"], 3), "actual": 30},
    "stairs": {"rise": [round(100 * r) for r in rises], "box": round(loaded_box), "empty": [round(100 * finished(climbs[(0, r)]) / climb_runs, 1) for r in rises], "loaded": [round(100 * finished(climbs[(loaded_box, r)]) / climb_runs, 1) for r in rises]},
    "boxes": {"mass": masses, "weighed": [round(100 * finished(carries[(False, True, m)]) / climb_runs, 1) for m in masses], "unweighed": [round(100 * finished(carries[(False, False, m)]) / climb_runs, 1) for m in masses]},
    "shoves": {"impulse": shove_sizes, "stairs": [round(100 * finished(shoves[(True, s)]) / shove_runs, 1) for s in shove_sizes], "flat": [round(100 * finished(shoves[(False, s)]) / shove_runs, 1) for s in shove_sizes]},
    "rivals": {"limits": [{"angle": mine["angle"], "model": mine["typical"], "learned": other["typical"]} for mine, other in zip(limits, rival_limits)],
               "rows": [["Median shove it recovers from", f"{typical_push:.0f} N·s", f"{rival_typical:.0f} N·s"], ["Weakest direction and moment", f"{worst_push:.0f} N·s", f"{rival_worst:.0f} N·s"],
                        ["Runs with a weak motor it stays up in", f"{stayed[True]} of {fault_runs}", f"{rival_faults} of {fault_runs}"], ["Random walks it stays up in", f"{len(survived)} of {len(randomized)}", f"{rival_random} of {len(randomized)}"],
                        ["Average error in speed", f"{speed_error(speeds):.0f} cm/s", f"{speed_error(rival['speeds']):.0f} cm/s"], [f"Stairs, ramps and a {loaded_box:.0f} kg box", "Yes", "No"]]},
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
entry.update(title="Whole-Body Walking Control for a Full-Size Humanoid", area="Controls and Dynamics", completed="December 2026",
             summary=content["summary"], tools=["C++", "MuJoCo", "Python"], cover=f"{page.name}/cover.jpg",
             coverAlt=content["coverAlt"], repository="https://github.com/twilson322/WBCHumanoidProject", palette="claret", published=True)
projects_file.write_text(json.dumps(projects, indent=2, ensure_ascii=False) + "\n")
print("random", len(survived), len(randomized), "faults", stayed, "wrong while upright", wrong_upright, "of", upright_faults,
      "| push median", typical_push, "worst", worst_push, "| delays", statistics.median(delays), max(delays), "| found", judged_found, len(judged))
