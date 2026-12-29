#!/usr/bin/env bash
# Runs a CI step. If it fails, its error lines become an annotation, which the run's page shows without a sign-in.
log=$(mktemp)
"$@" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then
  msg=$(grep -aiE 'error|fail|\*\*\*|not found|no such|traceback|undefined' "$log" | grep -v '^::' | head -40)
  [ -n "$msg" ] || msg=$(tail -40 "$log")
  msg=${msg//'%'/'%25'}; msg=${msg//$'\r'/}; msg=${msg//$'\n'/'%0A'}
  echo "::error title=$* (exit $rc)::$msg"
fi
exit "$rc"
