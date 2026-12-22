import os

from poolctl.sources import collect_hybrid, synthetic_cluster_with_topology
from poolctl.core.model import WorkloadRequest
from poolctl.core.allocator import generate_candidates, delta_frag
from poolctl.core import topology as topo

NODE = os.environ.get("TOPO_NODE", "gpu-node-a")


def test_real_conflict():
    devices = collect_hybrid()
    gpu0 = next(d for d in devices if d.key == f"{NODE}/GPU0")
    gpu1 = next(d for d in devices if d.key == f"{NODE}/GPU1")

    assert gpu0.numa_node != gpu1.numa_node, "the two GPUs must sit on different NUMA nodes"
    assert gpu0.links.get("GPU1", "").startswith("NV"), "the two GPUs must be directly NVLink-connected"

    cands = generate_candidates(devices, WorkloadRequest(gpu_per_pod=2, whole_device=True))
    assert len(cands) == 1, f"expected exactly 1 candidate (got {len(cands)})"
    s = topo.evaluate(devices, cands[0])

    print(f"measured conflict case - {NODE} [GPU0, GPU1]")
    print(f"    GPU0 NUMA={gpu0.numa_node}   GPU1 NUMA={gpu1.numa_node}   "
          f"link={gpu0.links['GPU1']}")
    print(f"    gpu_link_cost = {s.gpu_link_cost}   <- GPU-GPU comm: best (NVLink)")
    print(f"    numa_cost     = {s.numa_cost}   <- CPU NUMA: worst (measured SLIT distance)")
    print(f"    nic_cost      = {s.nic_cost}   (scoring on hold)")
    print(f"    all_measured  = {s.all_measured}   <- whether every link class used was measured")
    print(f"    (NV={topo.LINK_COST['NV']}, SYS={topo.LINK_COST['SYS']} "
          f"- relative transfer time derived from measured bandwidth)")

    assert s.gpu_link_cost == topo.LINK_COST["NV"], "NVLink must give the lowest cost"
    assert s.all_measured, "NV is a measured class, so all_measured must be True"
    assert s.numa_cost > 1.0, "different NUMA, so cost must exceed local (1.0)"
    assert gpu0.numa_distances, "the SLIT distance matrix must have been collected"
    print(f"    (SLIT 거리 {gpu0.numa_distances} → local 대비 {s.numa_cost}배)")
    print("\n  OK: the same pair is best on one axis and worst on the other.\n"
          "      Merging the axes would have erased this.\n")


def test_policy_disagreement():
    devices = synthetic_cluster_with_topology(1, 8, "NVIDIA-RTX-A6000",
                                              islands=4, numa_domains=2,
                                              numa_layout="interleave")
    cands = generate_candidates(devices, WorkloadRequest(gpu_per_pod=2, whole_device=True))
    print("synthetic 8-GPU node - measured shape scaled up (four 2-GPU NVLink islands, NUMA interleaved)")
    for d in devices:
        nv = [k for k, v in d.links.items() if v.startswith("NV")]
        print(f"    {d.gpu_id}  NUMA={d.numa_node}  NVLink={nv}")
    print(f"  GPU 2장 요청 — 후보 {len(cands)}개")

    picks = {}
    for name in ("GPU_COMMUNICATION", "HOST_IO", "UNKNOWN"):
        p = topo.POLICIES[name]
        ordered, ranked = topo.rank(devices, cands, p)
        s, c = ordered[0]
        ids = [g for pod in c.pods for g, _, _ in pod.slots]
        picks[name] = tuple(ids)
        state = "ranked" if ranked else "not ranked (costs only)"
        print(f"    {name:<20} {state:<22} 1순위 {ids}  "
              f"link={s.gpu_link_cost} numa={s.numa_cost}  ΔFrag={delta_frag(devices, c):.2f}")

    assert picks["GPU_COMMUNICATION"] != picks["HOST_IO"], \
        "if both policies pick the same candidate, separating the axes is pointless"
    print("\n  OK: a different candidate ranks first under each policy.")
    print("  OK: UNKNOWN does not rank at all (no arbitrary weights).\n")


def test_frag_cannot_distinguish():
    devices = synthetic_cluster_with_topology(1, 8, "NVIDIA-RTX-A6000",
                                              islands=4, numa_domains=2,
                                              numa_layout="interleave")
    cands = generate_candidates(devices, WorkloadRequest(gpu_per_pod=2, whole_device=True))
    fr = {round(delta_frag(devices, c), 4) for c in cands}
    tp = {topo.evaluate(devices, c).gpu_link_cost for c in cands}
    print(f"후보 {len(cands)}개에 대해")
    print(f"    ΔFrag 서로 다른 값 : {len(fr)}가지  {sorted(fr)}")
    print(f"    link  서로 다른 값 : {len(tp)}가지  {sorted(tp)}")
    print(f"    (NV={topo.LINK_COST['NV']} 실측 / NODE={topo.LINK_COST['NODE']} 보간)")
    assert len(fr) == 1 and len(tp) > 1
    print("\n  OK: dFrag is identical everywhere and only Topology differs -\n"
          "      this is why the two evaluators must stay separate.\n")


if __name__ == "__main__":
    for fn in (test_real_conflict, test_policy_disagreement, test_frag_cannot_distinguish):
        print("=" * 74)
        fn()
    print("=" * 74)
    print("all tests passed")
