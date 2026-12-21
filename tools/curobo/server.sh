set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
source dojo-runtime/activate.sh
cd "$here"
export PYTHONPATH="$PWD/../mj350:$PWD/../../RoboDojo-TRON2/third_party/curobo"
export CUDA_VISIBLE_DEVICES=${GPU:-0} OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE PYTHONUNBUFFERED=1 CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export TRON2_REACH_LIB="$PWD/validate.so"
if [[ ! -e validate.so || parallel.cc -nt validate.so || scan_kernel.cc -nt validate.so ]]; then
    mj="$PWD/../mj350/mujoco"
    g++ -O3 -fPIC -std=c++17 -shared -fopenmp parallel.cc -I"$mj/include" -Wl,-rpath,"$mj" "$mj/libmujoco.so.3.5.0" -o validate.so
fi
exec python -u "$@"
