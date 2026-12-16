#!/bin/bash
# Every 30 s: spark-2 vLLM gen tok/s, running, per-request tok/s, vLLM cgroup disk reads/s, MemAvailable, Engram table % in page cache.
out=$1
pq(){ curl -s localhost:9090/api/v1/query --data-urlencode "query=$1" | python3 -c 'import sys,json;r=json.load(sys.stdin)["data"]["result"];print(round(float(r[0]["value"][1]),1) if r else "na")'; }
echo "time gen_tok_s running tok_s_per_req vllm_reads_s mem_avail_gb engram_cached_pct video" >> $out
while true; do
  g=$(pq 'rate(vllm:generation_tokens_total{instance=~"spark-2.tail.*"}[1m])'); r=$(pq 'vllm:num_requests_running{instance=~"spark-2.tail.*"}')
  rest=$(ssh -o ConnectTimeout=10 spark-2 'id=$(docker inspect -f {{.Id}} vllm_node); f=/sys/fs/cgroup/system.slice/docker-$id.scope/io.stat; s(){ awk "{for(i=2;i<=NF;i++){split(\$i,k,\"=\"); if(k[1]==\"rios\")ri+=k[2]}} END{print ri+0}" $f; }; a=$(s); sleep 10; b=$(s); echo $(( (b-a)/10 )) $(awk "/MemAvailable/{printf \"%.1f\", \$2/1048576}" /proc/meminfo) $(python3 ~/engram_resident.py) $(docker ps -q -f name=idea-rank-spark-media-video-1 | grep -q . && echo up || echo stopped)')
  pr=$(python3 -c "print(round($g/$r,2) if '$r' not in ('na','0','0.0') and '$g'!='na' else 'na')" 2>/dev/null)
  echo "$(date +%T) $g $r $pr $rest" >> $out
  sleep 20
done
