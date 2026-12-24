#!/bin/zsh
# Pause running A6 work (SIGSTOP) when unplugged below a battery threshold; resume
# (SIGCONT) when AC returns. Exits once the autopilot has ended and nothing is paused.
# Usage: power_watchdog.sh <log-file> [min-percent, default 25] [autopilot, default a6_autopilot.sh]
LOG=$1; MIN=${2:-25}; AP=${3:-a6_autopilot.sh}; paused=0
PAT='pseudomarble.models.train|Blender -b|crossview_measure.py|a6_unity.py|a7_unity.py'
while :; do
  b=$(pmset -g batt)
  pct=$(echo "$b" | grep -Eo '[0-9]+%' | head -1 | tr -d %)
  if [[ $b != *"AC Power"* ]] && (( ${pct:-100} < MIN )); then
    if (( ! paused )); then
      pkill -STOP -f "$PAT"; paused=1
      echo "$(date -u +%T) watchdog: paused work, battery ${pct}% < ${MIN}% unplugged" >> $LOG
    fi
  elif (( paused )) && [[ $b == *"AC Power"* ]]; then
    pkill -CONT -f "$PAT"; paused=0
    echo "$(date -u +%T) watchdog: resumed work on AC" >> $LOG
  fi
  if (( ! paused )) && [[ -z $(pgrep -f $AP) ]]; then exit 0; fi
  sleep 60
done
