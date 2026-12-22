from dataclasses import asdict
import json

from poolctl.sources import collect_hybrid
from poolctl.core.model import WorkloadRequest
from poolctl.interface import PoolManager, SchedulerRequest
from poolctl.adapters import MockSchedulerAdapter


def show(r):
    print(f"  {r.candidate_count} candidate(s) (returned {len(r.candidates)}, truncated={r.truncated})")
    for c in r.candidates[:6]:
        where = " ".join(f"{p.node_id}[{','.join(s.gpu_id+':'+s.profile+'@'+str(s.placement) for s in p.slots)}]"
                         for p in c.pods)
        t = c.topology
        print(f"    {c.candidate_id}  ΔFrag {c.fragmentation.delta_frag:>5.2f}  "
              f"link {t.gpu_link_cost:>4.1f}  numa {t.numa_cost:>3.0f}  "
              f"calib={t.calibrated}  {where}")
    if len(r.candidates) > 6:
        print(f"    ... ({len(r.candidates)-6} more)")
    if r.diagnostics:
        print(f"    diagnostics: {r.diagnostics}")


def main():
    pm = PoolManager(collect_hybrid())
    sched = MockSchedulerAdapter(strategy="min_link", seed=1)

    print("=" * 78)
    print("[0] initial pool state")
    print("  ", json.dumps(pm.pool_state(), ensure_ascii=False))

    for i, (label, wl) in enumerate([
        ("2 whole GPUs, one pod", WorkloadRequest(gpu_per_pod=2, whole_device=True)),
        ("1 unit of 20GiB", WorkloadRequest(gpu_per_pod=1, memory_per_gpu=20)),
        ("1 unit of 20GiB (same request again)", WorkloadRequest(gpu_per_pod=1, memory_per_gpu=20)),
    ]):
        rid = f"req-{i+1}"
        print("\n" + "=" * 78)
        print(f"[{i+1}] {label}   request_id={rid}")
        print("-" * 78)

        print("  (1) Scheduler -> PoolManager : request candidates")
        resp = pm.evaluate(SchedulerRequest(request_id=rid, workload=wl))

        print("  (2) PoolManager -> Scheduler : candidates + per-axis evaluations")
        show(resp)
        assert not any(hasattr(c, "total_score") for c in resp.candidates)

        print("  (3) Scheduler : final selection")
        sel = sched.select(resp, reason="mock policy")
        if sel is None:
            print("     cannot select - no candidates")
            continue
        print(f"     {sel.decided_by} → {sel.selected_candidate_id} ({sel.reason})")

        print("  (4) PoolManager : reserve (with re-validation)")
        rr = pm.reserve(sel)
        print(f"     ok={rr.ok} placements={rr.placements}")
        print("     Pool:", json.dumps(pm.pool_state(), ensure_ascii=False))

    print("\n" + "=" * 78)
    print("[error path] reserve with an unknown candidate_id")
    resp = pm.evaluate(SchedulerRequest("req-x", WorkloadRequest(gpu_per_pod=1,
                                                                 memory_per_gpu=20)))
    from poolctl.interface import SelectionResult
    bad = SelectionResult("req-x", "cand-deadbeef0000", "mock")
    print("  ", pm.reserve(bad).reason)

    print("\n[error path] unsatisfiable request -> diagnostics")
    r = pm.evaluate(SchedulerRequest("req-y", WorkloadRequest(gpu_per_pod=8,
                                                              whole_device=True)))
    show(r)


if __name__ == "__main__":
    main()
