from dataclasses import dataclass
from itertools import combinations
from typing import Optional

LINK_COST = {
    "NV": 1.00,
    "PIX": 2.26,
    "PXB": 3.52,
    "PHB": 4.78,
    "NODE": 6.04,
    "SYS": 7.30,
}

LINK_BANDWIDTH_GBS = {
    "NV": 52.77,
    "SYS": 7.23,
    "PIX": None, "PXB": None, "PHB": None, "NODE": None,
}


WORKLOAD_SENSITIVITY = {
    "resnet50-ddp": {"link": 0.375, "numa": 0.010, "source": "experiments/resnet_ddp.py"},
}


def bandwidth_of(cls):
    if cls is None:
        return None
    return LINK_BANDWIDTH_GBS.get("NV" if cls.startswith("NV") else cls)


LINK_COST_SOURCE = {
    "NV": "measured", "SYS": "measured",
    "PIX": "interpolated", "PXB": "interpolated",
    "PHB": "interpolated", "NODE": "interpolated",
}

UNKNOWN_COST = LINK_COST["SYS"]


def calibration_state():
    return dict(LINK_COST_SOURCE)


def measured_classes():
    return {k for k, v in LINK_COST_SOURCE.items() if v == "measured"}


def calibrate_from_bandwidth(bw_gbs, reference=None):
    if not bw_gbs:
        return
    ref = reference or max(bw_gbs.values())
    for cls, bw in bw_gbs.items():
        LINK_COST[cls] = round(ref / bw, 2)
        LINK_COST_SOURCE[cls] = "measured"


def set_link_costs(mapping, source="measured"):
    LINK_COST.update(mapping)
    for cls in mapping:
        LINK_COST_SOURCE[cls] = source


def _numa_cost(da, db):
    a, b = da.numa_node, db.numa_node
    if a is None or b is None:
        return 0.0
    dist = da.numa_distances or db.numa_distances
    if not dist:
        return 1.0 if a == b else 2.0
    local = dist.get(a) if a == b else (da.numa_distances or {}).get(a)
    local = local or min(dist.values())
    return round(dist.get(b, max(dist.values())) / local, 2)


def numa_measured(dev):
    return bool(dev.numa_distances)


def _link_cost(cls):
    if cls is None:
        return UNKNOWN_COST
    if cls.startswith("NV"):
        return LINK_COST["NV"]
    return LINK_COST.get(cls, UNKNOWN_COST)


@dataclass(frozen=True)
class TopologyScore:
    gpu_link_cost: float
    numa_cost: float
    nic_cost: Optional[float]
    inter_pod_cost: Optional[float]
    pod_pairs: int
    pairs: int
    detail: tuple
    all_measured: bool = False

    def as_dict(self):
        return {"gpu_link_cost": self.gpu_link_cost,
                "numa_cost": self.numa_cost,
                "nic_cost": self.nic_cost,
                "inter_pod_cost": self.inter_pod_cost,
                "pod_pairs": self.pod_pairs,
                "pairs": self.pairs,
                "all_measured": self.all_measured}


def evaluate(devices, candidate):
    by_key = {(d.node_id, d.gpu_id): d for d in devices}
    link = numa = 0.0
    pairs = 0
    detail = []

    for pod in candidate.pods:
        ids = [g for g, _, _ in pod.slots]
        for a, b in combinations(ids, 2):
            da, db = by_key[(pod.node_id, a)], by_key[(pod.node_id, b)]
            cls = da.links.get(b)
            lc = _link_cost(cls)
            nc = _numa_cost(da, db)
            link += lc
            numa += nc
            pairs += 1
            detail.append((a, b, cls or "?", lc, nc))

    used_classes = {d[2] for d in detail}
    all_measured = all(
        ("NV" if c.startswith("NV") else c) in measured_classes()
        for c in used_classes) if used_classes else True

    nic_vals = []
    for pod in candidate.pods:
        for g, _, _ in pod.slots:
            d = by_key[(pod.node_id, g)]
            if d.nic_affinity:
                nic_vals.append(min(_link_cost(v) for v in d.nic_affinity.values()))
    nic = float(sum(nic_vals)) if nic_vals else None

    nodes = [p.node_id for p in candidate.pods]
    pod_pairs = len(nodes) * (len(nodes) - 1) // 2
    inter = float(sum(1 for i in range(len(nodes))
                      for j in range(i + 1, len(nodes))
                      if nodes[i] != nodes[j])) if pod_pairs else 0.0

    return TopologyScore(link, numa, nic, inter, pod_pairs, pairs,
                         tuple(detail), all_measured)


@dataclass(frozen=True)
class TopologyPolicy:
    name: str
    axes: tuple
    note: str
    validated: bool = False

    def key(self, score):
        if not self.axes:
            return None
        vals = []
        for ax in self.axes:
            v = getattr(score, ax)
            if v is None:
                return None
            vals.append(v)
        return tuple(vals)

    def applicable(self, score):
        return self.key(score) is not None


GPU_COMMUNICATION = TopologyPolicy(
    "GPU_COMMUNICATION", ("gpu_link_cost", "numa_cost"),
    "GPU-to-GPU communication dominates (distributed training). Link first, NUMA second. "
    "VALIDATED: ResNet-50 DDP shows link sensitivity 37.5% vs numa 1.0%",
    validated=True)

HOST_IO = TopologyPolicy(
    "HOST_IO", ("numa_cost", "gpu_link_cost"),
    "Host memory / CPU preprocessing dominates. NUMA first, GPU link second")

DISTRIBUTED_TRAINING = TopologyPolicy(
    "DISTRIBUTED_TRAINING", ("inter_pod_cost", "gpu_link_cost", "numa_cost"),
    "Distributed training (DDP/NCCL). Pack pods together, prefer NVLink inside a pod. "
    "AXIS ORDER NOT VALIDATED - needs the workload sensitivity experiment")

NETWORK_COMMUNICATION = TopologyPolicy(
    "NETWORK_COMMUNICATION", ("nic_cost", "gpu_link_cost", "numa_cost"),
    "Inter-node network dominates. NIC affinity first. SCORING ON HOLD - not validated")

UNKNOWN = TopologyPolicy(
    "UNKNOWN", (),
    "Workload characteristics unknown. No arbitrary weights - per-axis costs are passed through as-is")

POLICIES = {p.name: p for p in
            (GPU_COMMUNICATION, HOST_IO, DISTRIBUTED_TRAINING,
             NETWORK_COMMUNICATION, UNKNOWN)}


def rank(devices, candidates, policy=UNKNOWN):
    scored = [(evaluate(devices, c), c) for c in candidates]
    if not scored or policy.key(scored[0][0]) is None:
        return scored, False
    return sorted(scored, key=lambda sc: policy.key(sc[0])), True


def describe(devices, candidate):
    s = evaluate(devices, candidate)
    if not s.detail:
        return "(single GPU - no pairs)"
    return "  ".join(f"{a}-{b}:{c}(link {lc}/numa {nc})" for a, b, c, lc, nc in s.detail)
