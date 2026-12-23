"""Builds the project page's data from the saved studies in results/ and the text in
docs/page.template.json.

    python3 tools/export_web_data.py <site page folder> <site projects.json>

It stops if a study no longer supports a sentence in the template.
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).parent.parent
MOTOR_NAMES = {
    "hip_ie": "Hip yaw",
    "hip_aa": "Hip roll",
    "hip_fe": "Hip pitch",
    "knee_fe": "Knee",
    "ankle_ie": "Ankle roll",
    "ankle_pd": "Ankle pitch",
}
UNJUDGED_MOTOR = "ankle_ie"  # it works too gently for the monitor to judge
ROBOT_MASS_KG = 80.9
STANDARD_STAIR_RISE = 0.17
KNEE_FAULT_TIME, KNEE_FAULT_PERCENT = (6, 30)
LOOP_TIMINGS = ("estimator", "dynamics", "planning_and_solving", "monitor")
# The staircase of apps/study.cpp, to tell falls on the way up from falls on the way down.
STAIR_START, START_SHIFT, START_COUNT, LENGTH_GOING_UP = (1.2, 0.04, 12, 4 * 0.29)


def load(name, folder="results"):
    return json.loads((ROOT / folder / f"{name}.json").read_text())


def require(condition, message):
    if not condition:
        sys.exit(f"{message}; update the text")


def grouped(runs, *keys):
    groups = defaultdict(list)
    for run in runs:
        groups[tuple(run[key] for key in keys)].append(run)
    return groups


def standing(runs):
    return [run for run in runs if not run["fell"]]


def motor_of(run):
    return run["joint"].split("_", 1)[1]


def percent_finished(runs):
    return round(100 * sum(run["finished"] for run in runs) / len(runs), 1)


def always_finished_up_to(runs_by_level):
    """The highest level at which every run finished, there and at every lower level."""
    highest = 0
    for level, runs in sorted(runs_by_level.items()):
        if not all(run["finished"] for run in runs):
            break
        highest = level
    return highest


def speed_study(runs):
    walked = standing(runs)
    fastest = max(walked, key=lambda run: run["command"])
    numbers = {
        "topSpeed": f"{fastest['command']:.1f}",
        "topSpeedExact": f"{fastest['speed']:.2f}",
        "backward": f"{abs(min(run['command'] for run in walked)):.1f}",
        "speedMiss": f"{100 * max(abs(abs(run['command']) - run['speed']) for run in walked):.0f}",
        "tooFast": f"{max(run['command'] for run in runs):.1f}",
    }
    chart = [
        {
            "command": run["command"],
            "speed": round(math.copysign(run["speed"], run["command"] or 1), 3),
            "fell": run["fell"],
        }
        for run in runs
    ]
    return (numbers, chart)


def average_speed_error(runs):
    forward = [run for run in standing(runs) if 0 <= run["command"] <= 0.8]
    return 100 * mean(abs(run["command"] - run["speed"]) for run in forward)


def push_limits(runs):
    """One entry per direction, over all the moments in a step at which the push arrived."""
    impulses_by_angle = defaultdict(list)
    for run in runs:
        impulses_by_angle[round(run["angle"], 4)].append(run["impulse"])
    return [
        {"angle": angle, "worst": min(impulses), "typical": median(impulses), "best": max(impulses)}
        for angle, impulses in sorted(impulses_by_angle.items())
    ]


def push_study(runs):
    limits = push_limits(runs)
    typical = median(run["impulse"] for run in runs)
    numbers = {
        "directions": str(len(limits)),
        "typicalPush": f"{typical:.0f}",
        "worstPush": f"{min(limit['worst'] for limit in limits):.0f}",
        "pushSpeed": f"{typical / ROBOT_MASS_KG:.1f}",
    }
    return (numbers, limits)


def found_in(run):
    return next((fault for fault in run["faults"] if fault["joint"] == run["joint"]), None)


def fault_study(runs):
    responding = [run for run in runs if run["respond"]]
    ignoring = [run for run in runs if not run["respond"]]
    delays = [1000 * (found_in(run)["at"] - run["start"]) for run in runs if found_in(run)]
    judged = [run for run in runs if motor_of(run) != UNJUDGED_MOTOR]
    wrongly_blamed = [
        run
        for run in standing(runs)
        if any(fault["joint"] != run["joint"] for fault in run["faults"])
    ]
    require(not wrongly_blamed, "the monitor blamed a healthy motor while the robot was standing")
    numbers = {
        "stayedOn": str(len(standing(responding))),
        "stayedOff": str(len(standing(ignoring))),
        "faultRuns": str(len(responding)),
        "judged": str(len(judged)),
        "judgedFound": str(sum(found_in(run) is not None for run in judged)),
        "findDelay": f"{median(delays):.0f}",
    }
    strengths = sorted({run["strength"] for run in runs}, reverse=True)

    def standing_counts(answers):
        return [
            [
                len(
                    [
                        run
                        for run in standing(answers)
                        if motor_of(run) == motor and run["strength"] == strength
                    ]
                )
                for strength in strengths
            ]
            for motor in MOTOR_NAMES
        ]

    runs_per_case = len(responding) // (len(MOTOR_NAMES) * len(strengths))
    chart = {
        "motors": list(MOTOR_NAMES.values()),
        "strengths": strengths,
        "runs": runs_per_case,
        "kept": {"true": standing_counts(responding), "false": standing_counts(ignoring)},
    }
    return (numbers, chart)


def knee_trace(trace):
    found_at = trace["outcome"]["faults"][0]["at"]
    shown = [row for row in trace["rows"] if KNEE_FAULT_TIME - 0.5 <= row[0] <= KNEE_FAULT_TIME + 2]
    chart = {
        "time": [round(row[0], 2) for row in shown],
        "strength": [round(100 * row[1], 1) for row in shown],
        "speed": [round(row[4], 3) for row in shown],
        "start": KNEE_FAULT_TIME,
        "found": round(found_at, 3),
        "actual": KNEE_FAULT_PERCENT,
    }
    return ({"kneeDelay": f"{1000 * (found_at - KNEE_FAULT_TIME):.0f}"}, chart)


def stair_study(runs):
    by_box = defaultdict(dict)
    for (box, rise), climbs in grouped(runs, "box", "rise").items():
        by_box[box][rise] = climbs
    empty, loaded_box = (0, max(by_box))
    rises = sorted(by_box[empty])
    runs_per_case = len(by_box[empty][rises[0]])
    sure_rise = {box: always_finished_up_to(by_rise) for box, by_rise in by_box.items()}
    require(
        sure_rise[empty] >= STANDARD_STAIR_RISE,
        "the robot no longer climbs an ordinary staircase every time",
    )

    def fell_going_up(index, run):
        first_stair = STAIR_START + START_SHIFT * (index % runs_per_case % START_COUNT)
        return run["distance"] < first_stair + LENGTH_GOING_UP

    falls = [(index, run) for index, run in enumerate(runs) if run["fell"]]
    numbers = {
        "box": f"{loaded_box:.0f}",
        "climbRuns": str(runs_per_case),
        "sureRise": f"{100 * sure_rise[empty]:.0f}",
        "sureRiseBox": f"{100 * sure_rise[loaded_box]:.0f}",
        "falls": str(len(falls)),
        "fallsDown": str(sum((not fell_going_up(index, run) for index, run in falls))),
    }
    chart = {
        "rise": [round(100 * rise) for rise in rises],
        "box": round(loaded_box),
        "empty": [percent_finished(by_box[empty][rise]) for rise in rises],
        "loaded": [percent_finished(by_box[loaded_box][rise]) for rise in rises],
    }
    return (numbers, chart)


def next_heavier(masses, mass):
    return masses[masses.index(mass) + 1]


def box_study(runs):
    on_flat = grouped([run for run in runs if not run["stairs"]], "weigh", "box")
    masses = sorted({box for _, box in on_flat})
    by_mass = {weighs: {box: on_flat[weighs, box] for box in masses} for weighs in (True, False)}
    heaviest = {weighs: always_finished_up_to(by_mass[weighs]) for weighs in (True, False)}
    require(heaviest[True] > heaviest[False], "weighing the box no longer helps")
    numbers = {
        "heaviest": f"{heaviest[True]:.0f}",
        "tooHeavy": f"{next_heavier(masses, heaviest[True]):.0f}",
        "tooHeavyBlind": f"{next_heavier(masses, heaviest[False]):.0f}",
    }
    chart = {
        "mass": masses,
        "weighed": [percent_finished(by_mass[True][mass]) for mass in masses],
        "unweighed": [percent_finished(by_mass[False][mass]) for mass in masses],
    }
    return (numbers, chart)


def kept_up(runs):
    return len(standing([run for run in runs["faults"] if run["respond"]]))


def weakest(limits, name):
    return min(limit["worst"] for limit in limits[name])


def rival_study(own, learned):
    """Compares the model-based controller with the learned one. Both hold the runs of the same
    studies.
    """
    typical = {
        name: median(run["impulse"] for run in runs["pushes"])
        for name, runs in (("own", own), ("learned", learned))
    }
    walks = len(own["randomized"])
    walked = {
        "own": len(standing(own["randomized"])),
        "learned": len(standing(learned["randomized"])),
    }
    require(
        walked["learned"] > walked["own"]
        and kept_up(learned) < kept_up(own)
        and (typical["learned"] < typical["own"]),
        "the comparison of the two controllers changed sides",
    )
    fault_runs = sum(run["respond"] for run in own["faults"])
    limits = {"own": push_limits(own["pushes"]), "learned": push_limits(learned["pushes"])}
    numbers = {
        "walks": str(walks),
        "survivedWalks": str(walked["own"]),
        "ownFalls": str(walks - walked["own"]),
        "rivalFalls": str(walks - walked["learned"]),
        "rivalSpeedError": f"{average_speed_error(learned['speeds']):.0f}",
    }
    chart = {
        "limits": [
            {"angle": mine["angle"], "model": mine["typical"], "learned": other["typical"]}
            for mine, other in zip(limits["own"], limits["learned"])
        ],
        "rows": [
            [
                "Typical shove it recovers from",
                f"{typical['own']:.0f} N·s",
                f"{typical['learned']:.0f} N·s",
            ],
            [
                "Shove in its weakest direction",
                f"{weakest(limits, 'own'):.0f} N·s",
                f"{weakest(limits, 'learned'):.0f} N·s",
            ],
            [
                "Stays up on a weak motor",
                f"{kept_up(own)} of {fault_runs}",
                f"{kept_up(learned)} of {fault_runs}",
            ],
            [
                "Stays up when all is random",
                f"{walked['own']} of {walks}",
                f"{walked['learned']} of {walks}",
            ],
            [
                "Typical error in speed",
                f"{average_speed_error(own['speeds']):.0f} cm/s",
                f"{average_speed_error(learned['speeds']):.0f} cm/s",
            ],
            ["Stairs, ramps and boxes", "Yes", "No"],
        ],
    }
    return (numbers, chart)


def course_study(runs):
    """Falls on the page's courses, for the optimizer and for both networks."""
    walkers = {"optimizer": "My program", "taught": "Learned from it", "alone": "Learned alone"}
    names = {
        ("flat", False): "Flat ground",
        ("flat", True): "Flat ground, shoved",
        ("ramps", False): "Ramps",
        ("ramps", True): "Ramps, shoved",
        ("stairs", False): "Stairs",
        ("stairs", True): "Stairs, shoved",
    }
    falls = {(run["ground"], run["shoved"], run["walker"]): run["falls"] for run in runs}
    walks = runs[0]["walks"]
    calm = sum(falls[ground, False, "taught"] for ground in ("flat", "ramps", "stairs"))
    require(calm == 0, "the taught network now falls without a shove")
    require(
        falls["stairs", False, "alone"] == falls["ramps", False, "alone"] == walks,
        "the network that learned alone now climbs",
    )
    chart = {
        "walkers": list(walkers.values()),
        "rows": [
            [name, *[f"{falls[(*key, walker)]} of {walks} fell" for walker in walkers]]
            for key, name in names.items()
        ],
    }
    shoved = {
        walker: sum(falls[ground, True, walker] for ground in ("flat", "ramps", "stairs"))
        for walker in walkers
    }
    numbers = {
        "calmWalks": str(3 * walks),
        "taughtShoved": str(shoved["taught"]),
        "ownShoved": str(shoved["optimizer"]),
    }
    return (numbers, chart)


def filled(value, numbers):
    if isinstance(value, str):
        return value.format(**numbers)
    if isinstance(value, list):
        return [filled(item, numbers) for item in value]
    return {key: filled(item, numbers) for key, item in value.items()}


def register(projects_path, slug, content):
    registry = json.loads(projects_path.read_text())
    entry = next((project for project in registry["projects"] if project["slug"] == slug), None)
    require(entry, f"{slug} is not in {projects_path}")
    entry.update(summary=content["summary"], coverAlt=content["coverAlt"])
    projects_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n")


def main(page_folder, projects_path):
    own = {name: load(name) for name in ("speeds", "pushes", "faults", "randomized")}
    learned = {name: load(f"learned_{name}") for name in own}
    timing, training, notes = (
        load("timing"),
        load("training", "policy"),
        load("development_log", "docs"),
    )
    speed_numbers, speeds = speed_study(own["speeds"])
    push_numbers, limits = push_study(own["pushes"])
    fault_numbers, faults = fault_study(own["faults"])
    knee_numbers, trace = knee_trace(load("knee_trace"))
    stair_numbers, stairs = stair_study(load("stairs"))
    box_numbers, boxes = box_study(load("boxes"))
    rival_numbers, rivals = rival_study(own, learned)
    course_numbers, courses = course_study(load("courses"))
    numbers = {
        **speed_numbers,
        **push_numbers,
        **fault_numbers,
        **knee_numbers,
        **stair_numbers,
        **box_numbers,
        **rival_numbers,
        **course_numbers,
        "tickMean": f"{timing['mean']:.2f}",
        "trainingHours": f"{training['hours']:g}",
        "trainingSteps": f"{training['steps_million']:g}",
        "firstPush": str(notes["first_push_limit_Ns"]),
        "timedPush": str(notes["push_limit_after_timing_Ns"]),
        "falseTouchdown": str(notes["false_touchdown_height_cm"]),
    }
    content = filled(load("page.template", "docs"), numbers)
    for step, name in zip(content["loop"], LOOP_TIMINGS):
        step["ms"] = timing[name]
    data = {
        "content": content,
        "pushLimits": limits,
        "speeds": speeds,
        "faults": faults,
        "trace": trace,
        "stairs": stairs,
        "boxes": boxes,
        "rivals": rivals,
        "courses": courses,
        "random": [
            {
                "payload": round(run["payload"], 1),
                "impulse": round(run["impulse"], 1),
                "fell": run["fell"],
            }
            for run in own["randomized"]
        ],
    }
    (page_folder / "data").mkdir(exist_ok=True)
    (page_folder / "data/humanoid.json").write_text(
        json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    )
    register(projects_path, page_folder.name, content)
    print(json.dumps(numbers, ensure_ascii=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
