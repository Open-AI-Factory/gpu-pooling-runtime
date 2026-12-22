from dataclasses import dataclass, field, replace
from typing import Optional


@dataclass(frozen=True)
class Partition:
    name: str
    units: int
    placements: tuple
    memory_gib: float


@dataclass(frozen=True)
class Allocation:
    workload_id: str
    profile: str
    placement: int
    memory_gib: float = 0.0
    compute_share: float = 0.0
    tenant: str = None
    exclusive: bool = True


AVAILABLE = "AVAILABLE"
PARTIALLY_ALLOCATED = "PARTIALLY_ALLOCATED"
SATURATED = "SATURATED"
RESERVED = "RESERVED"


@dataclass
class LogicalGPUDevice:
    node_id: str
    gpu_id: str
    vendor: str
    model: str
    runtime: str
    state: str
    total_units: int
    partitions: dict
    used: frozenset = frozenset()

    uuid: str = None
    dra_device: str = None
    partition_devices: dict = field(default_factory=dict)

    sharing_mode: str = "none"
    allocations: tuple = ()
    safety_ratio: float = 0.9
    compute_oversubscribe: float = 1.0
    max_workloads: int = None

    numa_node: int = None
    numa_distances: dict = field(default_factory=dict)
    pcie_bus: str = None
    links: dict = field(default_factory=dict)
    nic_affinity: dict = field(default_factory=dict)

    @property
    def key(self):
        return f"{self.node_id}/{self.gpu_id}"

    def placements(self, profile):
        p = self.partitions[profile]
        return [s for s in p.placements
                if all(u not in self.used for u in range(s, s + p.units))]

    def capacity(self, profile):
        if profile not in self.partitions:
            return 0
        p = self.partitions[profile]
        n, taken = 0, set(self.used)
        for s in p.placements:
            if (profile, s) in self.partition_devices:
                if not self.allocations_at(profile, s):
                    n += 1
                continue
            span = range(s, s + p.units)
            if all(u not in taken for u in span):
                n += 1
                taken.update(span)
        return n


    def allocations_at(self, profile, start):
        return [a for a in self.allocations
                if a.profile == profile and a.placement == start]

    def reserved_memory_at(self, profile, start):
        return sum(a.memory_gib for a in self.allocations_at(profile, start))

    def reserved_compute_at(self, profile, start):
        return sum(a.compute_share for a in self.allocations_at(profile, start))

    def allocatable_memory(self, profile):
        return self.partitions[profile].memory_gib * self.safety_ratio

    def admission_state(self, profile, start):
        here = self.allocations_at(profile, start)
        if not here:
            return AVAILABLE
        if any(a.exclusive for a in here):
            return RESERVED
        mem_left = self.allocatable_memory(profile) - self.reserved_memory_at(profile, start)
        cmp_left = self.compute_oversubscribe - self.reserved_compute_at(profile, start)
        cnt_ok = self.max_workloads is None or len(here) < self.max_workloads
        return PARTIALLY_ALLOCATED if (mem_left > 0 and cmp_left > 0 and cnt_ok) else SATURATED

    def can_admit(self, profile, start, req):
        p = self.partitions.get(profile)
        if p is None:
            return False, "NO_SUCH_PROFILE"

        here = self.allocations_at(profile, start)
        span = set(range(start, start + p.units))
        instantiated = (profile, start) in self.partition_devices
        units_free = instantiated or not (span & self.used)

        want_shared = getattr(req, "sharing_mode", "exclusive") != "exclusive"

        if not want_shared:
            if here:
                return False, "OCCUPIED_EXCLUSIVE_REQUEST"
            if not units_free:
                return False, "PLACEMENT_IN_USE"
            return True, None

        if self.sharing_mode == "none":
            return False, f"DEVICE_SHARING_DISABLED(sharing_mode={self.sharing_mode})"
        if req.sharing_mode != self.sharing_mode:
            return False, f"SHARING_MODE_MISMATCH(device={self.sharing_mode}, request={req.sharing_mode})"
        if any(a.exclusive for a in here):
            return False, "OCCUPIED_BY_EXCLUSIVE"
        if not here and not units_free:
            return False, "PLACEMENT_IN_USE"

        need_mem = req.memory_per_gpu or 0.0
        have_mem = self.allocatable_memory(profile) - self.reserved_memory_at(profile, start)
        if need_mem > have_mem:
            return False, (f"MEMORY_INSUFFICIENT("
                           f"need {need_mem}, left {round(have_mem, 2)} of "
                           f"{p.memory_gib}x{self.safety_ratio})")

        need_cmp = req.compute_share or 0.0
        have_cmp = self.compute_oversubscribe - self.reserved_compute_at(profile, start)
        if need_cmp > have_cmp:
            return False, (f"COMPUTE_INSUFFICIENT(need {need_cmp}, left {round(have_cmp, 2)})")

        if self.max_workloads is not None and len(here) >= self.max_workloads:
            return False, f"MAX_WORKLOADS({self.max_workloads})"

        return True, None

    def admissible_placements(self, profile, req):
        p = self.partitions.get(profile)
        if p is None:
            return []
        starts = set(p.placements)
        starts |= {a.placement for a in self.allocations if a.profile == profile}
        starts |= {pl for (pr, pl) in self.partition_devices if pr == profile}
        return [s for s in sorted(starts) if self.can_admit(profile, s, req)[0]]

    def with_allocation(self, alloc):
        return replace(self,
                       used=self.used | frozenset(
                           range(alloc.placement,
                                 alloc.placement + self.partitions[alloc.profile].units)),
                       allocations=self.allocations + (alloc,))

    def without_workload(self, workload_id):
        keep = tuple(a for a in self.allocations if a.workload_id != workload_id)
        gone = [a for a in self.allocations if a.workload_id == workload_id]
        used = set(self.used)
        for a in gone:
            span = set(range(a.placement, a.placement + self.partitions[a.profile].units))
            still = any(k.profile == a.profile and k.placement == a.placement for k in keep)
            if not still:
                used -= span
        return replace(self, used=frozenset(used), allocations=keep)

    def place(self, profile, start):
        p = self.partitions[profile]
        return replace(self, used=self.used | frozenset(range(start, start + p.units)))

    def free(self, profile, start):
        p = self.partitions[profile]
        return replace(self, used=self.used - frozenset(range(start, start + p.units)))


@dataclass
class WorkloadRequest:
    gpu_per_pod: int = 1
    replica: int = 1
    allow_multi_node: bool = False

    memory_per_gpu: Optional[float] = None
    whole_device: bool = False

    sharing_mode: str = "exclusive"
    compute_share: Optional[float] = None
    workload_id: Optional[str] = None
    tenant: Optional[str] = None
    vendor: Optional[list] = None
    model: Optional[list] = None
    partition_type: Optional[list] = None

    @property
    def gpu_count(self):
        return self.gpu_per_pod * self.replica


@dataclass(frozen=True)
class PodAssignment:
    replica_index: int
    node_id: str
    slots: tuple


@dataclass(frozen=True)
class CandidateGPUSet:
    pods: tuple
