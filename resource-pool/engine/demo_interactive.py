import argparse
import sys

from poolctl.core.model import WorkloadRequest
from poolctl.core.allocator import (generate_candidates, explain_combinations,
                                    frag_breakdown, group_by_node)
from poolctl.core import topology as topo
from poolctl.interface import PoolManager, SchedulerRequest
from poolctl.adapters import MockSchedulerAdapter
from poolctl.sources import (collect_hybrid,
                             synthetic_cluster_with_topology)

W = 74
def head(n, t): print(f"\n{'='*W}\n[{n}] {t}\n{'='*W}")
def yn(b):     return "YES" if b else "NO "


def bar(dev, width=None):
    n = dev.total_units
    return "[" + "".join("#" if i in dev.used else "." for i in range(n)) + "]"


def load(source):
    if source == "cluster":
        return collect_hybrid(), "real cluster (kubectl + nvidia-smi + sysfs)"
    devs = synthetic_cluster_with_topology(1, 4, "NVIDIA-RTX-A6000",
                                           islands=2, numa_domains=2,
                                           numa_layout="interleave",
                                           prefix="mock-a6000")
    devs += synthetic_cluster_with_topology(
        1, 1, "NVIDIA-RTX-PRO-6000-Blackwell-Server-Edition",
        prefix="mock-blackwell")
    return devs, "synthetic devices (not measured - for logic checking)"


def show_pool(devices):
    for node, devs in sorted(group_by_node(devices).items()):
        print(f"\n{node}")
        for d in devs:
            state = "RESERVED " if d.used else "AVAILABLE"
            mem = max(p.memory_gib for p in d.partitions.values())
            print(f"  {d.gpu_id}")
            print(f"    model      : {d.model}")
            print(f"    memory     : {mem} GiB")
            print(f"    state      : {state}   {bar(d)}")
            print(f"    numa_node  : {d.numa_node}   distances {d.numa_distances or '(not collected)'}")
            print(f"    partitions : {', '.join(d.partitions)}")
            if d.links:
                print(f"    links      : {d.links}")


def ask(a):
    def q(p, d):
        v = input(f"  {p} [{d}]: ").strip()
        return v or str(d)
    a.gpu_per_pod = int(q("GPU per Pod", a.gpu_per_pod))
    a.replica = int(q("Replica", a.replica))
    a.memory = float(q("Memory per GPU GiB (0=no constraint)", a.memory or 0))
    a.multi_node = q("Allow multi node? (y/N)", "n").lower().startswith("y")
    a.whole_device = q("Whole GPU? (Y/n)", "y").lower().startswith("y")
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["cluster", "mock"], default="cluster")
    ap.add_argument("--gpu-per-pod", type=int, default=2)
    ap.add_argument("--replica", type=int, default=1)
    ap.add_argument("--memory", type=float, default=40)
    ap.add_argument("--multi-node", action="store_true")
    ap.add_argument("--whole-device", action="store_true", default=True)
    ap.add_argument("--partitioned", dest="whole_device", action="store_false")
    ap.add_argument("--strategy", default="min_link")
    ap.add_argument("--no-prompt", action="store_true",
                    help="run with args/defaults without prompting")
    a = ap.parse_args()

    given = {"--gpu-per-pod", "--replica", "--memory",
             "--multi-node", "--whole-device", "--partitioned"} & set(sys.argv)
    interactive = sys.stdin.isatty() and not a.no_prompt and not given

    devices, src_label = load(a.source)
    if interactive:
        print("=== GPU Resource Pool Demo ===  (Enter = default in brackets)")
        a = ask(a)

    req = WorkloadRequest(gpu_per_pod=a.gpu_per_pod, replica=a.replica,
                          allow_multi_node=a.multi_node,
                          memory_per_gpu=a.memory or None,
                          whole_device=a.whole_device)

    head(1, "Workload Request")
    print(f"  gpu_per_pod      : {req.gpu_per_pod}   (allocation units, not physical GPU count)")
    print(f"  replica          : {req.replica}")
    print(f"  allow_multi_node : {str(req.allow_multi_node).lower()}")
    print(f"  memory_per_gpu   : {req.memory_per_gpu} GiB")
    print(f"  whole_device     : {str(req.whole_device).lower()}")

    head(2, f"Current GPU Pool  —  {src_label}")
    show_pool(devices)

    head(3, "Candidate Generation  -  per-combination verdict")
    rows = explain_combinations(devices, req)
    for r in rows:
        print(f"\n  {' + '.join(r['gpus'])}")
        for name, ok, why in r["checks"]:
            print(f"    → {name:34s} {yn(ok)}" + (f"   {why}" if why else ""))
        if r["accepted"]:
            print("    => candidate generated")
        else:
            print(f"    ⇒ REJECT   reason = {r['reject_reason']}")

    cands = generate_candidates(devices, req)
    print(f"\n  {len(cands)} final candidate(s)")
    if not cands:
        print("  -> not placeable. stop")
        return

    head(4, "Fragmentation Evaluation  -  shape change after virtual placement")
    for i, c in enumerate(cands[:3], 1):
        cid = f"C{i:03d}"
        print(f"\n  {cid}  {' '.join(p.node_id+'['+','.join(s[0] for s in p.slots)+']' for p in c.pods)}")
        for node, b in frag_breakdown(devices, c).items():
            print(f"    node {node}")
            print(f"      {'shape':<18}{'before':>7}{'after':>6}{'delta':>6}{'weight':>7}")
            for row in b["rows"]:
                print(f"      {row['shape']:<18}{row['before']:>4}{row['after']:>4}"
                      f"{row['delta']:>+6}{row['weight']:>7}")
            print(f"      weighted capacity {b['weighted_before']} -> {b['weighted_after']}"
                  f"   (empty-node baseline {b['empty_capacity']})")
            print(f"      ΔFrag = ({b['weighted_before']}-{b['weighted_after']})"
                  f"/{b['empty_capacity']} = "
                  f"{(b['weighted_before']-b['weighted_after'])/b['empty_capacity']:.4f}")

    head(5, "Topology Evaluation  -  measured values")
    by_key = {(d.node_id, d.gpu_id): d for d in devices}
    for i, c in enumerate(cands[:3], 1):
        t = topo.evaluate(devices, c)
        print(f"\n  C{i:03d}")
        if not t.detail:
            print("    (single GPU - no pairs)")
        for aa, bb, cls, lc, nc in t.detail:
            node = c.pods[0].node_id
            da, db = by_key[(node, aa)], by_key[(node, bb)]
            bw = topo.bandwidth_of(cls)
            print(f"    {aa} ↔ {bb}")
            print(f"      link          : {cls}"
                  f"   (cost {lc}, {topo.LINK_COST_SOURCE.get('NV' if cls.startswith('NV') else cls)})")
            print(f"      bandwidth     : {bw if bw else 'not measured'} GB/s")
            print(f"      numa          : {da.numa_node} ↔ {db.numa_node}")
            print(f"      numa distance : {da.numa_distances.get(db.numa_node, '?')}"
                  f"   (cost {nc})")
            print(f"      NIC affinity  : {da.nic_affinity or '-'} / {db.nic_affinity or '-'}")
        print(f"    → gpu_link_cost={t.gpu_link_cost}  numa_cost={t.numa_cost}"
              f"  nic_cost={t.nic_cost}  all_measured={t.all_measured}")

    head(6, "CandidateResponse  -  what is handed to the Scheduler")
    pm = PoolManager(devices)
    sreq = SchedulerRequest("demo-001", req)
    resp = pm.evaluate(sreq)
    print(f"  {'id':<20}{'placement':<34}{'ΔFrag':>7}{'link':>6}{'numa':>6}")
    for c in resp.candidates:
        place = " ".join(p.node_id+"["+",".join(s.gpu_id for s in p.slots)+"]"
                         for p in c.pods)
        print(f"  {c.candidate_id:<20}{place:<34}"
              f"{c.fragmentation.delta_frag:>7.2f}"
              f"{c.topology.gpu_link_cost:>6.1f}{c.topology.numa_cost:>6.1f}")
    print("\n  NOTE: no total_score   no ranking   no final selection yet")

    head(7, "Mock Scheduler")
    sel = MockSchedulerAdapter(a.strategy).select(resp)
    print(f"  strategy = {a.strategy}")
    print(f"  selected_candidate_id = {sel.selected_candidate_id}")

    head(8, "Reserve")
    picked = next(c for c in resp.candidates
                  if c.candidate_id == sel.selected_candidate_id)
    keys = [(p.node_id, s.gpu_id) for p in picked.pods for s in p.slots]
    print("  BEFORE")
    for n, g in keys:
        d = next(x for x in pm.devices if (x.node_id, x.gpu_id) == (n, g))
        print(f"    {n}/{g} : {'RESERVED' if d.used else 'AVAILABLE'}  {bar(d)}")
    rr = pm.reserve(sel)
    print(f"\n  reserve({sel.selected_candidate_id})  →  ok={rr.ok}")
    print("\n  AFTER")
    for n, g in keys:
        d = next(x for x in pm.devices if (x.node_id, x.gpu_id) == (n, g))
        print(f"    {n}/{g} : {'RESERVED' if d.used else 'AVAILABLE'}  {bar(d)}")


if __name__ == "__main__":
    main()
