set -eu
source "$(dirname "$0")/env.sh"
while true;do
 for g in "$@";do
 if nvidia-smi -i "$g" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits|awk -F, '($1>13000&&$2<12){exit 0}{exit 1}';then
  if [ "$g" != 0 ] && [ ! -e large/val$([ "$g" = 1 ] && echo 2 || echo 3)/complete.json ];then continue;fi
  echo "$g";exit
 fi
 done
 sleep 10
done
