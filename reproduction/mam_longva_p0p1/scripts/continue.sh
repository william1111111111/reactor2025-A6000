set -eu
source "$(dirname "$0")/env.sh"
exec 9>logs/continue.lock
flock -n 9 || exit 0
export OMP_WAIT_POLICY=passive
job(){ "$PY" scripts/job.py "$@"; }
waitfile(){ until [ -s "$1" ];do sleep 10;done; }
freegpu(){ for g in 1 0 5 6 2 3 4 7;do
  if [ -z "$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader)" ] && [ "$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 44000 ];then export CUDA_VISIBLE_DEVICES=$g;return 0;fi
 done;return 1; }
infer(){
 for s in 2 3;do
  if [ -s large/test$s/complete.json ];then continue;fi
  waitfile configs/E$(printf "%02d" $((7+s)))/selection.json
  until freegpu;do sleep 25;done
  job E$(printf "%02d" $((7+s)))_test inferred configs/test.csv large/test$s/complete.json "$PY" -u scripts/testinfer.py "$s"
 done
}
score(){
 export NT=$2 CUDA_VISIBLE_DEVICES=$1
 for stage in main loss seeds;do
  if [ -s large/t_$stage/complete ];then continue;fi
  if [ "$stage" = loss ];then waitfile configs/E05/selection.json;fi
  if [ "$stage" = seeds ];then waitfile large/test3/complete.json;waitfile large/test2/complete.json;fi
  job E12_${stage}_$1 reevaluated configs/test.csv large/t_$stage/complete "$PY" -u scripts/testscore.py "$1" "$stage"
 done
}
infer & a=$!
for s in 1 2 3;do waitfile large/scores$s/complete;done
for unit in a b c d;do score cpu$unit 20 & done
waitfile large/t_main/complete
score cpue 16 &
wait "$a"
wait
for stage in main loss seeds;do test -s large/t_$stage/complete;done
echo "All TEST distances ready"
