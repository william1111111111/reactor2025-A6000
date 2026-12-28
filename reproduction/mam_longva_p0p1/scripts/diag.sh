set -eu
source "$(dirname "$0")/env.sh"
"$PY" scripts/job.py E15_select recomputed_stats configs/test.csv configs/test_cases.json "$PY" scripts/diagnose.py select
until test -f large/test1/1249.pt;do sleep 10;done
"$PY" scripts/job.py E08 reevaluated large/test1 tables/anchor_check.csv "$PY" scripts/diagnose.py anchor &
"$PY" scripts/job.py E15 recomputed_stats configs/test_cases.json figures/VA3.pdf "$PY" scripts/diagnose.py plots &
"$PY" scripts/job.py E11 reevaluated large/test1 tables/synchrony.csv "$PY" scripts/diagnose.py diag
wait
"$PY" scripts/job.py E13 recomputed_stats large/diagnostics tables/trajectory.csv test -s tables/trajectory.csv
