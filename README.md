# Humanoid Whole-Body Control

A C++ walking controller for a full-size humanoid, tested on Apptronik's published Apollo model in MuJoCo. It balances on
its own sensors, steps to catch itself when shoved, and finds and works around a leg motor that has lost torque.

![The robot mid-stride](docs/cover.jpg)

The same C++ runs live in the browser at
[whoistristanwilson.com/humanoid-whole-body-control](https://whoistristanwilson.com/humanoid-whole-body-control/), where
you can shove the robot and break its motors.

## What Runs Every Millisecond

| Part | File | Job |
| --- | --- | --- |
| State estimator | `src/state_estimator.cpp` | 21-state error-state Kalman filter on IMU, encoders and foot sensors |
| Step planner | `src/step_planner.cpp` | Footstep position and timing from the divergent component of motion |
| Whole-body solver | `src/whole_body_qp.cpp` | Quadratic program over joint accelerations and contact forces |
| Controller | `src/controller.cpp` | Swing foot, posture, joint loops, friction compensation |
| Fault monitor | `src/fault_monitor.cpp` | Momentum residual on every motor, and its remaining strength |

`src/plant.cpp` is the simulated robot. The controller holds its own copy of the model and never reads the plant's state
unless a run asks for it with `--exact-state`.

## Build and Run

Needs CMake, a C++17 compiler, Eigen and MuJoCo 3.3.2.

```
cmake -B build -DMUJOCO_ROOT=<mujoco folder>
cmake --build build -j
./build/test_controller
./build/walk --speed 0.6 --push-y 300 --weak l_knee_fe 0.3
./build/study            # every study, or name one: speeds pushes faults randomized knee_trace timing
```

`tools/tune.py` searches over the controller's settings. `tools/build_web.sh` compiles the same sources to WebAssembly for
the project page. `tools/make_model.py` regenerates `model/apollo.xml` from the published model.

## Limits

Simulation only. The floor is flat, the joints have no backlash or flex, and the joint damping and motor lag are my
estimates. See the project page for results and for what went wrong on the way.

## Third-Party Work

- Apollo model: Apptronik, from MuJoCo Menagerie, Apache 2.0 (`model/LICENSE-apollo`). This project has no connection to
  Apptronik.
- `third_party/eiquadprog`: dense active-set QP solver, LGPL 3.
