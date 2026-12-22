#!/usr/bin/env bash
set -u
NS=gpu-operator
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

pod_on() {
  kubectl get pods -n $NS -o json --field-selector "spec.nodeName=$1" 2>/dev/null \
    | python3 -c "
import json,sys
want=['nvidia-device-plugin-daemonset','gpu-feature-discovery','nvidia-operator-validator']
items=[p for p in json.load(sys.stdin)['items'] if p['status'].get('phase')=='Running']
for w in want:
    for p in items:
        if p['metadata']['name'].startswith(w):
            c=next((c['name'] for c in p['spec']['containers'] if c['name'].startswith(w)),
                   p['spec']['containers'][0]['name'])
            print(p['metadata']['name'], c); raise SystemExit
"
}

gpu_nodes() {
  {
    kubectl get nodes -l nvidia.com/gpu.present=true -o name 2>/dev/null | cut -d/ -f2
    kubectl get resourceslices -o jsonpath='{range .items[*]}{.spec.nodeName}{"\n"}{end}' 2>/dev/null
  } | grep -v '^$' | sort -u
}

on() { set -- "$1" $2 "${@:3}"; kubectl exec -n $NS "$2" -c "$3" -- "${@:4}" 2>&1; }

h() { echo; echo "=============================================================="; echo " $*"; echo "=============================================================="; }

probe() {
  h "1. 클러스터 · GPU 인벤토리"
  kubectl get nodes -l nvidia.com/gpu.present=true -o custom-columns='NODE:.metadata.name,GPU:.metadata.labels.nvidia\.com/gpu\.count,MODEL:.metadata.labels.nvidia\.com/gpu\.product,MIG:.metadata.labels.nvidia\.com/mig\.capable,EXT-RESOURCE:.status.capacity.nvidia\.com/gpu'
  echo "  * EXT-RESOURCE 는 device-plugin 이 광고하는 확장 리소스다. DRA 모드에서는 0 이 정상이며 실제 장수가 아니다."
  echo; kubectl version | head -2

  for N in $(gpu_nodes); do
    P=$(pod_on "$N")
    [ -z "$P" ] && { echo "  $N: nvidia-smi 를 가진 Pod 가 없다 (device-plugin / gpu-feature-discovery / operator-validator 전부 확인함)"; continue; }
    echo "  [$N] probe Pod = $P"
    h "2. GPU 기본 정보  —  $N"
    on "$N" "$P" nvidia-smi -L
    on "$N" "$P" nvidia-smi --query-gpu=index,name,mig.mode.current,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv

    h "3. MIG 형상과 배치 위치  —  $N"
    echo "\$ nvidia-smi mig -lgip"   ; on "$N" "$P" nvidia-smi mig -lgip
    echo; echo "\$ nvidia-smi mig -lgipp"; on "$N" "$P" nvidia-smi mig -lgipp

    h "4. 토폴로지 (GPU-GPU / NUMA / NIC)  —  $N"
    echo "\$ nvidia-smi topo -m"     ; on "$N" "$P" nvidia-smi topo -m
    echo; echo "\$ nvidia-smi nvlink -s"; on "$N" "$P" nvidia-smi nvlink -s
    echo; echo "\$ pci.bus_id"       ; on "$N" "$P" nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader
    echo; echo "\$ NUMA SLIT 거리"
    on "$N" "$P" sh -c 'for d in /sys/devices/system/node/node*/distance; do echo "$d: $(cat $d)"; done'
  done

  h "5. DRA 사용 가능 여부"
  echo "\$ kubectl get resourceslices"; kubectl get resourceslices 2>&1 | head -3
  echo "\$ kubectl get deviceclasses" ; kubectl get deviceclasses 2>&1 | head -3
  echo "\$ DRA 드라이버 Pod"          ; kubectl get pods -A 2>/dev/null | grep -i dra || echo "  없음"

  h "6. GPU 지정 가능 여부 — 실행 경로별 판단 근거"
  echo "[device-plugin 경로]"
  if kubectl get ds -n $NS nvidia-device-plugin-daemonset >/dev/null 2>&1; then
    kubectl get ds -n $NS nvidia-device-plugin-daemonset -o jsonpath='{.spec.template.spec.containers[0].env}' 2>/dev/null \
      | python3 -c "import json,sys;d=sys.stdin.read().strip();[print(f\"  {e['name']} = {e.get('value','(ref)')}\") for e in (json.loads(d) if d else [])]"
  else
    echo "  device-plugin DaemonSet 없음 → 이 경로로는 GPU 를 지정할 수 없다 (DRA 모드로 추정)"
  fi

  echo; echo "[DRA 경로]"
  NSLICE=$(kubectl get resourceslices --no-headers 2>/dev/null | wc -l)
  NCLASS=$(kubectl get deviceclasses --no-headers 2>/dev/null | grep -vc "No resources" || true)
  NDRV=$(kubectl get pods -A --no-headers 2>/dev/null | grep -c "dra-driver.*Running" || true)
  echo "  ResourceSlice : $NSLICE"
  echo "  DeviceClass   : $NCLASS"
  echo "  드라이버 Pod   : $NDRV Running"
  kubectl get deviceclasses --no-headers 2>/dev/null | awk '{print "    - "$1}'
  if [ "$NSLICE" -gt 0 ] && [ "$NCLASS" -eq 0 ]; then
    echo
    echo "  ⚠ ResourceSlice 는 게시됐는데 DeviceClass 가 없다."
    echo "    → ResourceClaim 을 만들 수 없어 GPU 지정이 불가능하다."
    echo "    복구: helm get manifest -n nvidia-dra-driver-gpu nvidia-dra-driver-gpu \\"
    echo "            | awk '/^---/{p=0} /kind: DeviceClass/{p=1} p' | kubectl apply -f -"
  elif [ "$NSLICE" -gt 0 ] && [ "$NCLASS" -gt 0 ]; then
    echo "  → DRA 경로로 GPU 지정 가능"
  fi
}

bw_cleanup() {
  kubectl delete job p2p-bandwidth -n default --ignore-not-found >/dev/null 2>&1
  kubectl delete resourceclaim p2p-bandwidth-claim -n default --ignore-not-found >/dev/null 2>&1
  kubectl delete configmap p2p-src -n default --ignore-not-found >/dev/null 2>&1
}

bandwidth() {
  h "8. GPU-GPU 대역폭 실측 (peer access on/off)"
  echo "⚠ gpu-node-a 의 GPU 2장을 약 1분간 점유한다."
  D="$SCRIPT_DIR"

  if ! kubectl get deviceclass gpu.nvidia.com >/dev/null 2>&1; then
    echo "  ✗ DeviceClass gpu.nvidia.com 이 없다 → ResourceClaim 을 쓸 수 없다."
    echo "    ./reproduce.sh probe 의 6단계가 복구 명령을 알려준다."
    return 1
  fi

  bw_cleanup
  kubectl create configmap p2p-src -n default --from-file=p2p_bandwidth.cu="$D/p2p_bandwidth.cu" \
    --dry-run=client -o yaml | kubectl apply -f - >/dev/null
  kubectl apply -f "$D/jobs/p2p-bandwidth.yaml"
  echo "  실행 중..."

  DEADLINE=$((SECONDS + 600))
  while [ -z "$(kubectl get job p2p-bandwidth -n default -o jsonpath='{.status.succeeded}{.status.failed}' 2>/dev/null)" ]; do
    if [ "$SECONDS" -ge "$DEADLINE" ]; then
      echo "  ✗ 600초 안에 끝나지 않았다. Pod 상태와 스케줄 실패 사유:"
      kubectl get pods -n default -l batch.kubernetes.io/job-name=p2p-bandwidth -o wide 2>&1 | sed 's/^/    /'
      kubectl describe pod -n default -l batch.kubernetes.io/job-name=p2p-bandwidth 2>/dev/null \
        | sed -n '/Events:/,$p' | head -12 | sed 's/^/    /'
      echo "    (정리하려면: kubectl delete job p2p-bandwidth resourceclaim p2p-bandwidth-claim -n default)"
      return 1
    fi
    sleep 5
  done

  kubectl logs -n default job/p2p-bandwidth
  bw_cleanup
}

code() (
  h "7. 논리 자원 풀 · 후보 생성 · ΔFrag"
  cd "$SCRIPT_DIR/../engine" || return 1
  echo "--- 단계별 확인 (실제 클러스터)"
  python3 demo_interactive.py --source cluster --gpu-per-pod 2 --memory 40 --no-prompt
  echo; echo "--- MIG 케이스"
  python3 demo_interactive.py --source cluster --gpu-per-pod 1 --memory 20 --partitioned --no-prompt
  echo; echo "--- 합성 자원 (4-GPU 노드)"
  python3 demo_interactive.py --source mock --gpu-per-pod 2 --memory 40 --no-prompt
  echo; echo "--- Scheduler I/F E2E"        ; python3 demo_e2e.py
  echo; echo "--- 토폴로지 검증 테스트"  ; python3 test_topology.py
)

bind() (
  h "9. DRA 실제 바인딩 확인 (ResourceClaim → Pod → UUID 대조)"
  echo "⚠ GPU 전체 2장과 MIG 인스턴스 1개를 각각 잠깐 점유한다."

  MISSING=""
  for DC in gpu.nvidia.com mig.nvidia.com; do
    kubectl get deviceclass "$DC" >/dev/null 2>&1 || MISSING="$MISSING $DC"
  done
  if [ -n "$MISSING" ]; then
    echo "  ✗ DeviceClass 없음:$MISSING → ResourceClaim 을 쓸 수 없다."
    echo "    ./reproduce.sh probe 의 6단계가 복구 명령을 알려준다."
    return 1
  fi

  cd "$SCRIPT_DIR/../engine" || return 1
  python3 demo_full_e2e.py
)

case "${1:-probe}" in
  probe) probe ;;
  code) code ;;
  bandwidth) bandwidth ;;
  bind) bind ;;
  all) probe; code; bandwidth; bind ;;
  *) echo "사용법: $0 [probe|code|bandwidth|bind|all]"; exit 1 ;;
esac
