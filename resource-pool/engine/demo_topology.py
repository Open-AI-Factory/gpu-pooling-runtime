from poolctl.sources import collect_hybrid, synthetic_cluster_with_topology
from poolctl.core.model import WorkloadRequest
from poolctl.core.allocator import generate_candidates, delta_frag
from poolctl.core import topology as topo


def table(devices, cands, title):
    print(f"\n{'='*78}\n{title}   ({len(cands)} candidates)\n{'='*78}")
    print(f"  {'placement':<22}{'dFrag':>7}{'link':>7}{'numa':>7}{'nic':>7}   links")
    rows = [(topo.evaluate(devices, c), c) for c in cands]
    for s, c in sorted(rows, key=lambda r: (r[0].gpu_link_cost, r[0].numa_cost))[:8]:
        ids = ",".join(g for p in c.pods for g, _, _ in p.slots)
        nic = f"{s.nic_cost:.0f}" if s.nic_cost is not None else "-"
        print(f"  {ids:<22}{delta_frag(devices,c):>7.2f}{s.gpu_link_cost:>7.0f}"
              f"{s.numa_cost:>7.0f}{nic:>7}   {s.detail[0][2] if s.detail else '-'}")
    if len(rows) > 8:
        print(f"  ... ({len(rows)-8} more)")


def policies(devices, cands):
    print(f"\n  {'policy':<22}{'primary axis':<16}{'link':>6}{'numa':>6}   note")
    for name in ("GPU_COMMUNICATION", "HOST_IO", "NETWORK_COMMUNICATION", "UNKNOWN"):
        p = topo.POLICIES[name]
        ordered, ranked = topo.rank(devices, cands, p)
        s, c = ordered[0]
        ids = ",".join(g for pod in c.pods for g, _, _ in pod.slots)
        note = "" if ranked else "not ranked - costs only"
        if name == "NETWORK_COMMUNICATION" and ranked:
            note = "not validated (needs calibration)"
        print(f"  {name:<22}{ids:<16}{s.gpu_link_cost:>6.0f}{s.numa_cost:>6.0f}   {note}")


if __name__ == "__main__":
    real = collect_hybrid()
    req = WorkloadRequest(gpu_per_pod=2, whole_device=True)
    c = generate_candidates(real, req)
    table(real, c, "[1] real cluster / 2 GPUs")
    print("\n  GPU0 is NUMA=0 and GPU1 is NUMA=1, yet they are NV4-linked:"
          " best on link, worst on numa. Merging the axes would erase this.")

    syn = synthetic_cluster_with_topology(1, 8, "NVIDIA-RTX-A6000",
                                          islands=4, numa_domains=2,
                                          numa_layout="interleave")
    c2 = generate_candidates(syn, req)
    table(syn, c2, "[2] synthetic 8-GPU (measured shape scaled up: 2-GPU NVLink islands, NUMA interleaved)")
    policies(syn, c2)
    print(f"\n  dFrag is {delta_frag(syn, c2[0]):.2f} for all 28 candidates."
          " The fragmentation axis cannot see this difference.")
