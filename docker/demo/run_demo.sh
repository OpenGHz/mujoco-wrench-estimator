#!/bin/bash
# Headless demo: upstream example + independent physics check.
# Prints "[demo] RESULT: PASS|FAIL" and exits 0|1.
set -u
cd "$(dirname "$0")/../.." || exit 1

status=0
echo "[demo] 1/2 upstream example: examples/estimate_in_simulation.py"
if out=$(python3 examples/estimate_in_simulation.py 2>&1); then
    echo "$out"
    grep -q "OK: estimated wrench matches" <<<"$out" || status=1
else
    echo "$out"; status=1
fi

echo "[demo] 2/2 physics check: docker/demo/physics_check.py"
python3 docker/demo/physics_check.py || status=1

if [ "$status" -eq 0 ]; then
    echo "[demo] RESULT: PASS"
else
    echo "[demo] RESULT: FAIL"
fi
exit "$status"
