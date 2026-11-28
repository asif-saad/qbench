#!/bin/zsh
# Run one full session unattended (all enabled devices in parallel), then the analysis.
# Usage: scripts/run_session.sh <SESSION_ID> <SESSION_INDEX> [--confirm] [--not-before YYYY-MM-DD]
# Without --confirm it is a dry run. Started by launchd for scheduled sessions; keeps the
# Mac awake (caffeinate) while jobs queue. submit_session.py refuses reruns of a session.
set -u
REPO="${0:A:h:h}"
cd "$REPO" || exit 1
SID="$1"; IDX="$2"; shift 2
CONFIRM=""; NOT_BEFORE=""
while (( $# )); do
  case "$1" in
    --confirm) CONFIRM="--confirm" ;;
    --not-before) NOT_BEFORE="$2"; shift ;;
  esac
  shift
done
STATUS="logs/${SID}_status.txt"
echo "$(date '+%Y-%m-%d %H:%M:%S %Z') start ${SID} ${CONFIRM:-dry-run}" >> "$STATUS"
if [[ -n "$NOT_BEFORE" && "$(date -u +%Y-%m-%d)" < "$NOT_BEFORE" ]]; then
  echo "$(date '+%F %T %Z') refused: before $NOT_BEFORE UTC" >> "$STATUS"; exit 1
fi
PY=.venv/bin/python
DEVICES=(ibm_kingston ibm_marrakesh iqm_garnet)
pids=()
for d in $DEVICES; do
  caffeinate -i $PY scripts/submit_session.py --session-id "$SID" --session-index "$IDX" \
    --devices "$d" $CONFIRM > "logs/${SID}_${d}.log" 2>&1 &
  pids+=($!)
done
rc=0
for i in {1..${#DEVICES}}; do
  wait ${pids[$i]}; r=$?
  echo "$(date '+%F %T %Z') ${DEVICES[$i]} exit $r" >> "$STATUS"
  (( r != 0 )) && rc=1
done
if [[ -n "$CONFIRM" ]]; then
  caffeinate -i make analyze > "logs/${SID}_analyze.log" 2>&1
  echo "$(date '+%F %T %Z') analyze exit $?" >> "$STATUS"
fi
echo "$(date '+%F %T %Z') done (devices rc $rc)" >> "$STATUS"
exit $rc
