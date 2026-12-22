#!/usr/bin/env bash
set -u
D="$(cd "$(dirname "$0")" && pwd)"
OUT="$D/results/resnet-ddp-dra-$(date +%Y%m%d).jsonl"
kubectl create configmap resnet-src -n default --from-file=resnet_ddp.py="$D/resnet_ddp.py" \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null
mkdir -p "$D/results"

run() {
  echo "── $1  (P2P_DISABLE=$2 SHM_DISABLE=$3 NUMA=$4)"
  kubectl delete job "$1" -n default --ignore-not-found >/dev/null 2>&1
  kubectl delete resourceclaim "$1-claim" -n default --ignore-not-found >/dev/null 2>&1
  sed -e "s/RESNET_JOB_NAME/$1/g" -e "s/P2P_VAL/$2/" -e "s/SHM_VAL/$3/" -e "s/NUMA_VAL/$4/" \
      "$D/jobs/resnet-ddp-dra.yaml" | kubectl apply -f - >/dev/null
  until [ -n "$(kubectl get job "$1" -n default -o jsonpath='{.status.succeeded}{.status.failed}' 2>/dev/null)" ]; do sleep 10; done
  kubectl logs -n default job/"$1" 2>&1 | grep -A2 "받은 GPU" | tail -2 | sed 's/^/     GPU: /'
  L=$(kubectl logs -n default job/"$1" 2>&1 | grep '^RESULT ' | sed 's/^RESULT //')
  if [ -n "$L" ]; then
    echo "$L" | python3 -c "import json,sys;d=json.load(sys.stdin);print(f\"   iter {d['iter_ms_mean']} ms (median {d['iter_ms_median']})  {d['images_per_sec']} img/s\")"
    echo "{\"case\":\"$1\",\"path\":\"dra\",$(echo "$L" | sed 's/^{//')" >> "$OUT"
  else
    echo "   실패:"; kubectl logs -n default job/"$1" 2>&1 | tail -6
  fi
  kubectl delete job "$1" -n default >/dev/null 2>&1
  kubectl delete resourceclaim "$1-claim" -n default --ignore-not-found >/dev/null 2>&1
}

run dra-p2p-on-numa-none   0 0 none
run dra-p2p-off-numa-none  1 1 none
run dra-p2p-on-numa0       0 0 0
run dra-p2p-on-numa1       0 0 1
echo; echo "결과: $OUT"
kubectl delete configmap resnet-src -n default >/dev/null 2>&1
