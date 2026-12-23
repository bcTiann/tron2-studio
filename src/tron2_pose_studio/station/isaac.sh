# This script runs over SSH, with stdin reserved for simulation commands after the source payload.
set -eo pipefail
root=$PWD
source "$root/../dojo-runtime/activate.sh"
cd "$root"
unset TRON2_GUI_SIM_CAMERAS
if [[ -n "${virtual_rig:-}" ]]; then
  if ! grep -q TRON2_GUI_SIM_CAMERAS env/robot_manager/robot_class/tron2.py; then
    echo "Update the Tron2 GUI RoboDojo overlay for virtual cameras" >&2
    exit 1
  fi
  export TRON2_GUI_SIM_CAMERAS="$virtual_rig"
fi
export PYTHONPATH="$root:$root/XPolicyLab" EVAL_NUM=1 PYTHONDONTWRITEBYTECODE=1
unset JPY_PARENT_PID ISAAC_JUPYTER_KERNEL ISAAC_JUPYTER_PYTHON_PACKAGE
# Concurrent launchers must not reserve the same GPU while Kit is still starting.
# Empty GPUs first. Sharing with other workloads needs an explicit GPU index.
candidates() {
  local devices card owners runtime
  devices=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu,memory.free --format=csv,noheader,nounits) || return 1
  awk -F, '$2<100 && $3<5 {print $1}' <<< "$devices"
  if [[ -n "${shared_gpu:-}" ]]; then
    awk -F, -v card="$shared_gpu" '$1==card && $2>=100 && $3<5 && $4>=8192 {print $1}' <<< "$devices"
  fi
  runtime=$(realpath -e "$root/../capx-runtime/python/bin" 2>/dev/null) || return 0
  while read -r card; do
    owners=$(nvidia-smi -i "$card" --query-compute-apps=process_name --format=csv,noheader)
    if [[ "$owners" == "$runtime/python" ]]; then
      echo "$card"
    fi
  done < <(awk -F, -v shared="${shared_gpu:-}" '$1!=shared && $2>=100 && $2<3300 && $3<5 && $4>16000 {print $1}' <<< "$devices")
}
# One snapshot per launch. A busy machine is a terminal result for this click.
available=$(candidates)
gpu=
while read -r candidate; do
  [[ -n "$candidate" ]] || continue
  exec 9>"$D/tmp/studio-gpu-$candidate.lock"
  if flock -n 9; then
    gpu=$candidate
    break
  fi
done <<< "$available"
if [[ -z "$gpu" ]]; then
  head -c "$size" >/dev/null
  echo "Isaac Lab · No idle GPU · $task" >&2
  exit 75
fi
work=$(mktemp -d "$D/tmp/studio-XXXXXX")
head -c "$size" >"$work/worker.py"
export CUDA_VISIBLE_DEVICES=$gpu
echo "Isaac Lab · $task · GPU $gpu · $work" >&2
port=$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
sed -e 's/^env_cfg_type:.*/env_cfg_type: tron2/' -e "s/^task_name:.*/task_name: $task/" \
  "$D/demo.yml" > "$work/demo.yml"
PYTHONPATH="$D/ws:$PYTHONPATH" CUDA_VISIBLE_DEVICES="" python -u -m client_server.ws.model_server \
  --config-path "$work/demo.yml" --host 127.0.0.1 --port "$port" >"$work/model.log" 2>&1 &
model=$!
trap 'kill -TERM "$model" 2>/dev/null || true' EXIT
python -u "$work/worker.py" --task_name "$task" --env_cfg_type tron2 --num_envs 1 --enable_cameras \
  --kit_args " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera --/renderer/activeGpu=$gpu --/renderer/multiGpu/enabled=false --/app/settings/persistent=false --/physics/physxDispatcher=true --/app/runLoops/main/rateLimitEnabled=false" \
  --device_id "$gpu" --policy_name demo_policy --port "$port" --additional_info tron2 --seed 0 --headless \
  3>&1 4<&0 </dev/null >"$work/isaac.log" 2>&1 || { tail -24 "$work/isaac.log" >&2; exit 1; }
