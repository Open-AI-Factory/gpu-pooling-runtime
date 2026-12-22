import json
import subprocess
import sys
import time

from poolctl.sources import collect_hybrid
from poolctl.core.model import WorkloadRequest
from poolctl.interface import PoolManager, SchedulerRequest
from poolctl.adapters import MockSchedulerAdapter
from poolctl.adapters.dra import to_resource_claim, describe

NS = "default"


def kubectl(args, inp=None):
    return subprocess.run(["kubectl"] + args, input=inp, capture_output=True,
                          text=True, timeout=180)


def cleanup(name):
    kubectl(["delete", "pod", f"{name}-pod", "-n", NS, "--ignore-not-found"])
    kubectl(["delete", "resourceclaim", name, "-n", NS, "--ignore-not-found"])


def run_case(label, wl, name):
    print(f"\n{'='*76}\n{label}\n{'='*76}")
    devices = collect_hybrid()
    pm = PoolManager(devices)

    print("(1) collect resources (DRA ResourceSlice + nvidia-smi)")
    for d in devices:
        print(f"     {d.key:26s} uuid={str(d.uuid)[:22]}...  {len(d.partition_devices)} partition(s)")

    print("\n(2) generate + evaluate candidates")
    resp = pm.evaluate(SchedulerRequest(name, wl))
    if not resp.candidates:
        print(f"     no candidates. diagnostics: {resp.diagnostics}")
        return False
    for c in resp.candidates[:4]:
        where = " ".join(f"{p.node_id}[{','.join(s.gpu_id+':'+s.profile+'@'+str(s.placement) for s in p.slots)}]"
                         for p in c.pods)
        print(f"     {c.candidate_id}  ΔFrag {c.fragmentation.delta_frag:>5.2f}"
              f"  link {c.topology.gpu_link_cost:>4.1f}  numa {c.topology.numa_cost:>4.1f}  {where}")
    if len(resp.candidates) > 4:
        print(f"     ... ({len(resp.candidates)-4} more)")

    print("\n(3) Scheduler selection (Mock)")
    sel = MockSchedulerAdapter("min_link").select(resp)
    print(f"     selected_candidate_id = {sel.selected_candidate_id}")

    print("\n(4) auto-generate ResourceClaim")
    cand = pm._pending[name][sel.selected_candidate_id]
    claim, mapping = to_resource_claim(devices, cand, name, NS)
    print(describe(mapping))

    print("\n(5) reserve + run pod")
    pm.reserve(sel)
    cleanup(name)
    pod = {
        "apiVersion": "v1", "kind": "Pod",
        "metadata": {"name": f"{name}-pod", "namespace": NS},
        "spec": {
            "restartPolicy": "Never",
            "resourceClaims": [{"name": "g", "resourceClaimName": name}],
            "containers": [{
                "name": "main",
                "image": "nvcr.io/nvidia/cuda:12.6.0-base-ubuntu22.04",
                "command": ["bash", "-lc", "nvidia-smi -L"],
                "resources": {"claims": [{"name": "g"}]},
            }],
        },
    }
    r = kubectl(["apply", "-f", "-"], json.dumps({"apiVersion": "v1", "kind": "List",
                                                  "items": [claim, pod]}))
    print("    ", r.stdout.strip().replace("\n", " | ") or r.stderr.strip()[:200])

    for _ in range(60):
        p = kubectl(["get", "pod", f"{name}-pod", "-n", NS,
                     "-o", "jsonpath={.status.phase}"]).stdout
        if p in ("Succeeded", "Failed"):
            break
        time.sleep(5)
    print(f"     Pod: {p}")

    print("\n(6) verify - did the pod actually get the requested GPUs")
    logs = kubectl(["logs", f"{name}-pod", "-n", NS]).stdout
    print("     what the container sees:")
    for l in logs.strip().splitlines():
        print(f"       {l}")
    want = {m["uuid"] for m in mapping}
    got = {w.rstrip(")") for tok in logs.split() for w in [tok] if w.startswith(("GPU-", "MIG-"))}
    ok = want <= got
    print(f"\n     requested UUID: {sorted(u[:24]+'...' for u in want)}")
    print(f"     actual UUID:    {sorted(u[:24]+'...' for u in got)}")
    print(f"     -> {'MATCH' if ok else 'MISMATCH'}")
    cleanup(name)
    return ok


if __name__ == "__main__":
    results = []
    results.append(run_case("[A] two whole A6000 GPUs (one pod)",
                            WorkloadRequest(gpu_per_pod=2, whole_device=True),
                            "e2e-a6000"))
    results.append(run_case("[B] one MIG partition (>=20GiB)",
                            WorkloadRequest(gpu_per_pod=1, memory_per_gpu=20,
                                            partition_type=["1g.24gb"]),
                            "e2e-mig"))
    print(f"\n{'='*76}")
    print(f"result: {sum(results)}/{len(results)} passed")
    sys.exit(0 if all(results) else 1)
