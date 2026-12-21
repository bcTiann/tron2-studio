#!/bin/bash
# Cross-compile against the 2.8.7 motion headers and the simulator's original ARM64 libraries.
set -eu
cd "$(dirname "$0")"
H=${1:?cross compiler bundle directory}
C=$H/cross/usr
bin=$(realpath ../../../..)/dojo-runtime/tron2-movep
mkdir -p "$bin"
export LD_LIBRARY_PATH=$C/lib/x86_64-linux-gnu PATH=$C/bin:$PATH
aarch64-linux-gnu-g++-11 --sysroot="$H/cross" -B"$C/aarch64-linux-gnu/bin" -std=c++17 -O2 -DNDEBUG \
 -I"$C/include" -I"$C/include/eigen3" -I"$H/install/mbl/include" movep.cpp \
 -Lfirmware/install/lib -lrobot_motion -lrobot_kinematics -lrobot_trajectory -Wl,--allow-shlib-undefined -o "$bin/plan.next"
mv "$bin/plan.next" "$bin/plan"
