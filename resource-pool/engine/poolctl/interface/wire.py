from ..core.model import WorkloadRequest
from .types import (SchedulerRequest, SelectionResult, CandidateResponse,
                    ReservationResult)

API_VERSION = "keti.poolmanager/v0.1"


def request_to_dict(req):
    w = req.workload
    return {
        "api_version": API_VERSION,
        "kind": "CandidateRequest",
        "request_id": req.request_id,
        "workload": {
            "gpu_per_pod": w.gpu_per_pod,
            "replica": w.replica,
            "allow_multi_node": w.allow_multi_node,
            "memory_per_gpu_gib": w.memory_per_gpu,
            "whole_device": w.whole_device,
            "vendor": list(w.vendor) if w.vendor else None,
            "model": list(w.model) if w.model else None,
            "partition_type": list(w.partition_type) if w.partition_type else None,
        },
        "max_candidates": req.max_candidates,
    }


def request_from_dict(d):
    w = d.get("workload", {})
    return SchedulerRequest(
        request_id=d["request_id"],
        workload=WorkloadRequest(
            gpu_per_pod=w.get("gpu_per_pod", 1),
            replica=w.get("replica", 1),
            allow_multi_node=w.get("allow_multi_node", False),
            memory_per_gpu=w.get("memory_per_gpu_gib"),
            whole_device=w.get("whole_device", False),
            vendor=w.get("vendor"),
            model=w.get("model"),
            partition_type=w.get("partition_type"),
        ),
        max_candidates=d.get("max_candidates"),
    )


def response_to_dict(resp):
    return {
        "api_version": API_VERSION,
        "kind": "CandidateResponse",
        "request_id": resp.request_id,
        "candidate_count": resp.candidate_count,
        "truncated": resp.truncated,
        "candidates": [{
            "candidate_id": c.candidate_id,
            "node_ids": list(c.node_ids),
            "feasibility": c.feasibility,
            "pods": [{
                "replica_index": p.replica_index,
                "node_id": p.node_id,
                "slots": [{"gpu_id": s.gpu_id, "profile": s.profile,
                           "placement": s.placement} for s in p.slots],
            } for p in c.pods],
            "fragmentation": {
                "delta_frag": c.fragmentation.delta_frag,
                "normalized": c.fragmentation.normalized,
            },
            "topology": {
                "gpu_link_cost": c.topology.gpu_link_cost,
                "numa_cost": c.topology.numa_cost,
                "nic_cost": c.topology.nic_cost,
                "inter_pod_cost": c.topology.inter_pod_cost,
                "pod_pairs": c.topology.pod_pairs,
                "pairs": c.topology.pairs,
                "calibrated": c.topology.calibrated,
                "calibration_source": c.topology.calibration_source,
            },
            "constraints": list(c.constraints),
        } for c in resp.candidates],
        "diagnostics": resp.diagnostics,
        "notes": list(resp.notes),
    }


def selection_to_dict(sel):
    return {
        "api_version": API_VERSION,
        "kind": "CandidateSelection",
        "request_id": sel.request_id,
        "selected_candidate_id": sel.selected_candidate_id,
        "decided_by": sel.decided_by,
        "reason": sel.reason,
    }


def selection_from_dict(d):
    return SelectionResult(
        request_id=d["request_id"],
        selected_candidate_id=d["selected_candidate_id"],
        decided_by=d.get("decided_by", "unknown"),
        reason=d.get("reason"),
    )


def reservation_to_dict(rr):
    return {
        "api_version": API_VERSION,
        "kind": "ReservationResult",
        "request_id": rr.request_id,
        "candidate_id": rr.candidate_id,
        "ok": rr.ok,
        "reason": rr.reason,
        "placements": [{"node_id": n, "gpu_id": g, "profile": p, "placement": s}
                       for n, g, p, s in rr.placements],
    }
