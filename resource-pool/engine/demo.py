from poolctl.sources import collect_hybrid, scaled_real_cluster
from poolctl.core.model import WorkloadRequest
from poolctl.core.allocator import generate_candidates, delta_frag, group_by_node


def run(devices, label, req):
    print(f"\n{'='*66}\n{label}\n{'='*66}")
    for node, devs in sorted(group_by_node(devices).items()):
        print(f"  {node:24s} {devs[0].model:>44s} × {len(devs)}")
    cands = generate_candidates(devices, req)
    need = "whole GPU" if req.whole_device else (
        f">={req.memory_per_gpu}GiB" if req.memory_per_gpu else "no constraint")
    print(f"\n  request: {req.gpu_per_pod} unit(s)/pod x {req.replica} replica(s), {need}, "
          f"multi-node={req.allow_multi_node}")
    print(f"  {len(cands)} candidate(s)")
    if not cands:
        print("  -> not placeable")
        return
    scored = sorted(((delta_frag(devices, c), c) for c in cands), key=lambda x: x[0])
    for d, c in scored[:3]:
        where = "  ".join(f"{p.node_id}[{','.join(s[0] for s in p.slots)}]" for p in c.pods)
        print(f"     ΔFrag {d:5.2f}   {where}")
    if len(scored) > 3:
        print(f"     ... ({len(scored)-3} more)")
    print(f"  -> best dFrag {scored[0][0]:.2f} / worst {scored[-1][0]:.2f}")


if __name__ == "__main__":
    print("[1] real cluster - collected via kubectl")
    real = collect_hybrid()
    run(real, "real cluster / 1 whole GPU", WorkloadRequest(gpu_per_pod=1, whole_device=True))
    run(real, "real cluster / 2 whole GPUs (one pod)", WorkloadRequest(gpu_per_pod=2, whole_device=True))

    print("\n\n[2] synthetic snapshot - same code, only the input differs")
    syn = scaled_real_cluster(3)
    run(syn, "synthetic x3 / 2 whole GPUs", WorkloadRequest(gpu_per_pod=2, whole_device=True))
