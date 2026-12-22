#!/bin/sh
# Compiles the controller, the estimator and MuJoCo to WebAssembly for the project page.
# Usage: tools/build_web.sh <mujoco source built with emcmake> <output folder>
set -e
cd "$(dirname "$0")/.."
mujoco=$1
emcc -O3 -std=c++17 -fexceptions -DEIGEN_NO_DEBUG \
  -Iinclude -Ithird_party -I"$mujoco/include" -I"${EIGEN:-/usr/include/eigen3}" \
  apps/live_web.cpp src/*.cpp third_party/eiquadprog/eiquadprog-fast.cpp \
  "$mujoco"/build-wasm/lib/*.a \
  -s MODULARIZE=1 -s EXPORT_NAME=HumanoidLive -s ALLOW_MEMORY_GROWTH=1 -s INITIAL_MEMORY=64MB -s FILESYSTEM=1 \
  -s DYNAMIC_EXECUTION=0 -s ENVIRONMENT=web,worker,node -s EXPORTED_RUNTIME_METHODS=ccall,cwrap,FS,UTF8ToString,HEAPF32 \
  -o "$2/humanoid-live.js"
ls -la "$2"/humanoid-live.*
