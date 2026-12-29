#!/bin/bash
# Run mem7.py on a job file (ARM SEED SPREAD), N at a time. usage: mem7.sh JOBS N
export PYTHONPATH=JAXFNE JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
H=SCRATCH; O=$H/memory7; mkdir -p "$O"
one() {
  n=$1_s$2_j$3
  [ -e "$O/$n.json" ] || VENV/bin/python "$H/mem7.py" "$@" "$O/$n.json" > "$O/$n.log" 2>&1
  echo "$n rc=$? $(date +%T)"
}
export -f one; export H O
xargs -a "$1" -P "$2" -L 1 bash -c 'one "$@"' _
echo "all done $(date +%T)"
