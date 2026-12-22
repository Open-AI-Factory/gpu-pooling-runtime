from dataclasses import replace
from poolctl.core.model import (LogicalGPUDevice, Partition, WorkloadRequest,
                                Allocation)
from poolctl.core.allocator import generate_candidates
from poolctl.sources import collect_hybrid, HARDWARE

W = 72
def h(t): print(f"\n{'='*W}\n{t}\n{'='*W}")


def mps_device():
    hw = HARDWARE["NVIDIA-RTX-PRO-6000-Blackwell-Server-Edition"]
    return LogicalGPUDevice(
        node_id="mock-node", gpu_id="GPU0", vendor="NVIDIA",
        model="NVIDIA-RTX-PRO-6000-Blackwell-Server-Edition",
        runtime="580", state="Ready", total_units=hw["total_units"],
        partitions={p.name: p for p in hw["partitions"]},
        sharing_mode="mps", safety_ratio=0.9,
        compute_oversubscribe=1.0, max_workloads=4)


def show(dev, profile="1g.24gb", start=0):
    p = dev.partitions[profile]
    print(f"    {profile}@{start}   state {dev.admission_state(profile, start)}")
    print(f"      memory  {dev.reserved_memory_at(profile, start):5.1f}"
          f" / {dev.allocatable_memory(profile):5.2f} GiB"
          f"   (total {p.memory_gib} x safety {dev.safety_ratio})")
    print(f"      compute {dev.reserved_compute_at(profile, start)*100:5.0f}%"
          f" / {dev.compute_oversubscribe*100:.0f}%")
    for a in dev.allocations_at(profile, start):
        print(f"      · {a.workload_id:10s} mem {a.memory_gib:4.1f} GiB"
              f"  compute {a.compute_share*100:3.0f}%"
              f"  {'exclusive' if a.exclusive else 'shared'}")


def try_admit(dev, name, mem, comp, mode="mps", profile="1g.24gb", start=0):
    req = WorkloadRequest(memory_per_gpu=mem, compute_share=comp,
                          sharing_mode=mode, workload_id=name)
    ok, why = dev.can_admit(profile, start, req)
    print(f"\n  [{name}] mem {mem} GiB / compute {comp*100:.0f}% / {mode}")
    print(f"    → {'ADMIT' if ok else 'REJECT'}" + (f"   {why}" if why else ""))
    if ok:
        dev = dev.with_allocation(Allocation(
            workload_id=name, profile=profile, placement=start,
            memory_gib=mem, compute_share=comp,
            exclusive=(mode == "exclusive")))
        show(dev, profile, start)
    return dev


if __name__ == "__main__":
    h("(1) real cluster - sharing is disabled")
    real = collect_hybrid()
    for d in real:
        print(f"  {d.key:26s} sharing_mode={d.sharing_mode}")
    req = WorkloadRequest(memory_per_gpu=10, compute_share=0.3, sharing_mode="mps")
    print(f"\n  MPS shared request (10GiB / 30%) -> {len(generate_candidates(real, req))} candidate(s)")
    d0 = real[0]
    print("  reject reason:", d0.can_admit(list(d0.partitions)[0], 0, req)[1])
    print("\n  -> correct: the measured label is nvidia.com/gpu.sharing-strategy=none")

    h("(2) sharing-enabled device (synthetic) - MPS inside a MIG 1g.24gb")
    dev = mps_device()
    print(f"  sharing_mode={dev.sharing_mode}  safety_ratio={dev.safety_ratio}"
          f"  max_workloads={dev.max_workloads}")
    show(dev)

    dev = try_admit(dev, "A", 6, 0.30)
    dev = try_admit(dev, "B", 8, 0.30)
    dev = try_admit(dev, "C", 5, 0.20)
    dev = try_admit(dev, "D", 12, 0.10)
    dev = try_admit(dev, "E", 1, 0.50)
    dev = try_admit(dev, "F", 1, 0.05, mode="exclusive")
    dev = try_admit(dev, "G", 2, 0.10)

    h("(3) state transition  AVAILABLE -> PARTIALLY_ALLOCATED -> SATURATED")
    print(f"  1g.24gb@0  {dev.admission_state('1g.24gb', 0)}"
          f"   (workloads {len(dev.allocations_at('1g.24gb', 0))}/{dev.max_workloads})")
    print("\n  other placements on the same GPU are still free:")
    for st in (3, 6, 9):
        print(f"    1g.24gb@{st}  {dev.admission_state('1g.24gb', st)}")
    print(f"    2g.48gb@6  {dev.admission_state('2g.48gb', 6)}")
    print("\n  -> state is per-partition. A whole GPU is not RESERVED as one unit.")

    h("(4) does this reach candidate generation")
    pool = [dev]
    for label, r in [
        ("MPS 3GiB/10%",   WorkloadRequest(memory_per_gpu=3, compute_share=0.10,
                                           sharing_mode="mps")),
        ("MPS 20GiB/10%",  WorkloadRequest(memory_per_gpu=20, compute_share=0.10,
                                           sharing_mode="mps")),
        ("MPS 22GiB/10%",  WorkloadRequest(memory_per_gpu=22, compute_share=0.10,
                                           sharing_mode="mps")),
        ("exclusive (whole GPU)", WorkloadRequest(memory_per_gpu=3, whole_device=True)),
    ]:
        c = generate_candidates(pool, r)
        where = sorted({f"{p.slots[0][1]}@{p.slots[0][2]}" for x in c for p in x.pods})
        print(f"  {label:20s} -> {len(c):2d} candidate(s)   {where}")
    print("\n  20GiB does not fit @0 (2.26 left) but fits as a new partition elsewhere.")
    print("  22GiB exceeds 1g (21.26), so only 2g/4g placements remain.")
    print("  an exclusive request cannot take a GPU that is already in use.")

    h("(5) workload ends -> resources returned")
    print(f"  before exit  1g.24gb@0  memory {dev.reserved_memory_at('1g.24gb',0)} GiB"
          f"  workloads {len(dev.allocations_at('1g.24gb',0))}")
    dev = dev.without_workload("B")
    print(f"  B exits -> memory {dev.reserved_memory_at('1g.24gb',0)} GiB"
          f"  workloads {len(dev.allocations_at('1g.24gb',0))}"
          f"  state {dev.admission_state('1g.24gb',0)}")
