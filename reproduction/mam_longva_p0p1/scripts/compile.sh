set -eu
source "$(dirname "$0")/env.sh"
g++ -O3 -fopenmp -fPIC -shared "$R/Test_bag/Mam-Reactor-LongVA/train_dtw.cpp" -o scripts/train_dtw.tmp
mv scripts/train_dtw.tmp scripts/train_dtw.so
"$PY" scripts/check_loss.py
"$PY" scripts/fit.py check
