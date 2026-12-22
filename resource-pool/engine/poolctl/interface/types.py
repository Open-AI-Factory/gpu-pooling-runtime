import hashlib
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class SchedulerRequest:
    request_id: str
    workload: "WorkloadRequest"
    max_candidates: Optional[int] = None


@dataclass(frozen=True)
class SlotPlacement:
    gpu_id: str
    profile: str
    placement: int


@dataclass(frozen=True)
class PodPlacement:
    replica_index: int
    node_id: str
    slots: tuple


@dataclass(frozen=True)
class FragmentationEval:
    delta_frag: float
    normalized: bool = True


@dataclass(frozen=True)
class TopologyEval:
    gpu_link_cost: Optional[float]
    numa_cost: Optional[float]
    nic_cost: Optional[float]
    inter_pod_cost: Optional[float]
    pod_pairs: int
    pairs: int
    calibrated: bool
    calibration_source: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CandidateEvaluationResult:
    candidate_id: str
    node_ids: tuple
    pods: tuple
    feasibility: str
    fragmentation: FragmentationEval
    topology: TopologyEval
    constraints: tuple = ()


@dataclass(frozen=True)
class CandidateResponse:
    request_id: str
    candidates: tuple
    candidate_count: int
    truncated: bool
    diagnostics: dict = field(default_factory=dict)
    notes: tuple = ()


@dataclass(frozen=True)
class SelectionResult:
    request_id: str
    selected_candidate_id: str
    decided_by: str
    reason: Optional[str] = None


@dataclass(frozen=True)
class ReservationResult:
    request_id: str
    candidate_id: str
    ok: bool
    reason: Optional[str] = None
    placements: tuple = ()


def candidate_id_of(candidate):
    parts = []
    for pod in candidate.pods:
        for gpu_id, profile, start in pod.slots:
            parts.append(f"{pod.node_id}|{gpu_id}|{profile}|{start}")
    key = ";".join(sorted(parts))
    return "cand-" + hashlib.sha1(key.encode()).hexdigest()[:12]
