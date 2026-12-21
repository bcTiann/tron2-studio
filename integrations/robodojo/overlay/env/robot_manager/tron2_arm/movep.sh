#!/bin/bash
set -eu
cd "$(dirname "$0")"
here=$PWD
bin=$(realpath ../../../..)/dojo-runtime/tron2-movep/plan
cd firmware
exec ./isolate ./arm "$bin" "$here/movep_limits.txt" "$PWD/install/etc/robot_description/tron2a/DACH_TRON2A/urdf/robot_zeromass_graser.urdf"
