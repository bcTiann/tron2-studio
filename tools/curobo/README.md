# TRON2 Studio workspace service

The optional workspace service enables the remote scanner through TRON2_CUROBO_HOST
and TRON2_CUROBO_DIR. Set TRON2_CUROBO_HOST to an empty string for a local run.
Set TRON2_CUROBO_DEEP=1 for a second independent 256-seed recovery block. The
normal scan uses 64 seeds and one 256-seed retry for endpoints without a valid
collision-free witness. The two configurations use independent SQLite keys.

## Boundary

- Both arms use the CURRENT limit profile. Custom and legacy profiles and
  per-solution metrics use the original Mac solver. Comparison mode can mix
  backends. A includes IK solutions rejected by collisions. B is collision-free.
- The Mac sends grid indices, the current scene, fixed contacts, tool transform,
  target orientation, joint positions and model fingerprints. The worker caches
  compiled scenes and seed banks independently. It resets qpos for each request.
- The normal workspace returns one witness per successful point. The C map
  receives all available end configurations. Local planning checks the path
  against the snapshot, using direct interpolation and then OMPL as required.
  Clicking a target always runs the local single-target solver. Provider motion
  modes and command dispatch do not use this service.
- Transport uses SSH stdio into a private Unix socket. A failed or mismatched
  request falls back to a local scan. No controller credentials or motion APIs
  are used.

## Deployment

Run package.py with the Studio Python environment, passing the robot_grasper.xml,
the Studio assembly URDF, the 2.8.7 robot_zeromass_graser.urdf and a new output
directory. It exports both arm models, MuJoCo binaries, and the matching Studio
scene and seed functions. Keep generated model assets outside version control.
Rebuild when changing the robot assets or the reach implementation.

Install the generated directory together with engine.py, coupled.py, parallel.cc,
daemon.py, relay.py and server.sh in the service WorkingDirectory. This deployment
uses the existing RoboDojo-TRON2 cuRobo checkout, dojo-runtime, and a private
MuJoCo 3.5.0 installation in ../mj350. The shell script uses a C++17 compiler
with OpenMP. A regenerated model must match the Mac's MuJoCo version.
The user service is tron2-studio-curobo.service on the GPU host. It checks both FK
models on startup. Check status with systemctl --user status
tron2-studio-curobo.service and inspect recent requests with journalctl --user
-u tron2-studio-curobo.service -n 20. No TCP port is opened.
