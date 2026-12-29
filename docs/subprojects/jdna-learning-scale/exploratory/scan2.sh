#!/bin/bash
# Run the lines of a job file (NAME ARM SEED D K [options]), N at a time. usage: scan2.sh JOBS N
export PYTHONPATH=JAXFNE JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
H=SCRATCH; O=$H/scan2; mkdir -p "$O"
one() {
  n=$1_s$3_D$4_K$5; arm=$2 s=$3 D=$4 K=$5; shift 5
  [ -e "$O/$n.json" ] || VENV/bin/python "$H/scan2.py" "$arm" "$s" "$D" "$K" "$O/$n.json" "$@" > "$O/$n.log" 2>&1
  echo "$n rc=$? $(date +%T)"
}
export -f one; export H O
xargs -a "$1" -P "$2" -L 1 bash -c 'one "$@"' _
echo "all done $(date +%T)"
