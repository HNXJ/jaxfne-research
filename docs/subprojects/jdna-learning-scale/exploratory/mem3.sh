#!/bin/bash
# Run mem3.py on a job file (SEED PRE SLOW C D EPV PV), N at a time. usage: mem3.sh JOBS N
export PYTHONPATH=JAXFNE JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
H=SCRATCH; O=$H/memory3; mkdir -p "$O"
one() {
  n=s$1_p$2_r$3_c$4_D$5_e$6
  [ -e "$O/$n.json" ] || VENV/bin/python "$H/mem3.py" "$@" "$O/$n.json" > "$O/$n.log" 2>&1
  echo "$n rc=$? $(date +%T)"
}
export -f one; export H O
xargs -a "$1" -P "$2" -L 1 bash -c 'one "$@"' _
echo "all done $(date +%T)"
