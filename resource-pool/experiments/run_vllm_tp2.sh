#!/usr/bin/env bash
set -u
D="$(cd "$(dirname "$0")" && pwd)"
OUT="$D/results/vllm-$(date +%Y%m%d).jsonl"
kubectl create configmap vllm-src -n default --from-file=vllm_bench.py="$D/vllm_bench.py" \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null
run() {
  echo "── $1  (TP=2 P2P_DISABLE=$2 SHM_DISABLE=0)"
  kubectl delete job "$1" -n default --ignore-not-found >/dev/null 2>&1
  kubectl delete resourceclaim "$1-claim" -n default --ignore-not-found >/dev/null 2>&1
  sed -e "s/VLLM_JOB/$1/g" -e "s/TP_VAL/2/" -e "s/GPU_COUNT/2/" \
      -e "s/P2P_VAL/$2/" -e "s/SHM_VAL/0/" "$D/jobs/vllm-bench.yaml" | kubectl apply -f - >/dev/null
  until [ -n "$(kubectl get job "$1" -n default -o jsonpath='{.status.succeeded}{.status.failed}' 2>/dev/null)" ]; do sleep 15; done
  L=$(kubectl logs -n default job/"$1" 2>&1 | grep '^RESULT ' | sed 's/^RESULT //')
  if [ -n "$L" ]; then
    echo "$L" | python3 -c "import json,sys;d=json.load(sys.stdin);print(f\"   {d['output_tokens_per_sec']} tok/s  ({d['elapsed_sec']}s, load {d['load_sec']}s)\")"
    echo "{\"case\":\"$1\",$(echo "$L" | sed 's/^{//')" >> "$OUT"
  else
    echo "   실패:"; kubectl logs -n default job/"$1" 2>&1 | tail -6
  fi
  kubectl delete job "$1" -n default >/dev/null 2>&1
  kubectl delete resourceclaim "$1-claim" -n default --ignore-not-found >/dev/null 2>&1
}
run vllm-tp2-p2pon  0
run vllm-tp2-p2poff 1
kubectl delete configmap vllm-src -n default >/dev/null 2>&1
