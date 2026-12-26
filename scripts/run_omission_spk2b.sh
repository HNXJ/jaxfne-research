#!/bin/bash
# OM-SPK-2B on HN's Mac: run_omission_spk2b.sh repeat|check|run SHA MAX_S
# One job through the machine's queue; the Mac stays awake meanwhile. Started by hand, also after a restart.
STEP=$1; SHA=$2; MAX=$3
L=$HOME/.cache/claude-tmp/boat_spk2b
H=$HOME/.local/share/jomission/om_spk2b
C=$L/repo
P=$L/venv/bin/python
mkdir -p "$H"
cd "$C" || exit 9
git diff --quiet "$SHA" HEAD -- jomission scripts docs/subprojects/omission/PLAN_OM_SPK_2B.md || { echo "wrong commit"; exit 9; }
{ echo "LAUNCH $STEP, sha $SHA"; date; uptime; } >> "$L/$STEP.log"
"$P" "$HOME/.claude/bin/suite_lock.py" --label "om-spk2b-$STEP" --ram-gb 8 --cpus 2 --max-s "$MAX" --wait-s 30000 -- \
  env OM_SPK2_GO="$SHA" PYTHONPATH="$C" JAX_PLATFORMS=cpu caffeinate -is "$P" -u scripts/run_omission_spk2b.py "$STEP" "$SHA" >> "$L/$STEP.log" 2>&1
rc=$?
# The runner reads this: a seed whose job had already ended when the machine restarted does not start again.
[ "$STEP" = run ] && echo "$rc $(date +%s)" >> "$H/job_ended"
{ date; uptime; echo "JOB_ENDED $STEP rc=$rc"; } >> "$L/$STEP.log"
exit $rc
