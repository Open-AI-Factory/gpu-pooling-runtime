#!/usr/bin/env bash
set -u
D="$(cd "$(dirname "$0")" && pwd)"
OUT="$D/results/vllm-$(date +%Y%m%d).jsonl"
mkdir -p "$D/results"
kubectl create configmap vllm-src -n default --from-file=vllm_bench.py="$D/vllm_bench.py" \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null

run() {
  echo "── $1  (TP=$2 GPUs=$3 P2P_DISABLE=$4)"
  kubectl delete job "$1" -n default --ignore-not-found >/dev/null 2>&1
  kubectl delete resourceclaim "$1-claim" -n default --ignore-not-found >/dev/null 2>&1
  sed -e "s/VLLM_JOB/$1/g" -e "s/TP_VAL/$2/" -e "s/GPU_COUNT/$3/" \
      -e "s/P2P_VAL/$4/" -e "s/SHM_VAL/$5/" "$D/jobs/vllm-bench.yaml" | kubectl apply -f - >/dev/null
  until [ -n "$(kubectl get job "$1" -n default -o jsonpath='{.status.succeeded}{.status.failed}' 2>/dev/null)" ]; do sleep 20; done
  kubectl logs -n default job/"$1" 2>&1 | grep -A"$3" "받은 GPU" | tail -"$3" | sed 's/^/     GPU: /'
  L=$(kubectl logs -n default job/"$1" 2>&1 | grep '^RESULT ' | sed 's/^RESULT //')
  if [ -n "$L" ]; then
    echo "$L" | python3 -c "import json,sys;d=json.load(sys.stdin);print(f\"   {d['output_tokens_per_sec']} tok/s  ({d['elapsed_sec']}s, load {d['load_sec']}s)\")"
    echo "{\"case\":\"$1\",$(echo "$L" | sed 's/^{//')" >> "$OUT"
  else
    echo "   실패:"; kubectl logs -n default job/"$1" 2>&1 | tail -12
  fi
  kubectl delete job "$1" -n default >/dev/null 2>&1
  kubectl delete resourceclaim "$1-claim" -n default --ignore-not-found >/dev/null 2>&1
}

run vllm-tp1        1 1 0 0
run vllm-tp2-p2pon  2 2 0 0
run vllm-tp2-p2poff 2 2 1 1
echo; echo "결과: $OUT"
kubectl delete configmap vllm-src -n default >/dev/null 2>&1
