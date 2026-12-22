from dataclasses import replace as _replace

from ..core.allocator import (generate_candidates, virtual_allocate, delta_frag,
                              group_by_node)
from ..core import topology as topo
from .types import (CandidateEvaluationResult, CandidateResponse, PodPlacement,
                    SlotPlacement, FragmentationEval, TopologyEval,
                    ReservationResult, candidate_id_of)


class PoolManager:
    def __init__(self, devices):
        self.devices = list(devices)
        self._pending = {}


    def pool_state(self):
        out = {}
        for node, devs in group_by_node(self.devices).items():
            out[node] = {
                "gpus": len(devs),
                "in_use": sum(1 for d in devs if d.used),
                "models": sorted({d.model for d in devs}),
            }
        return out


    def evaluate(self, req):
        cands = generate_candidates(self.devices, req.workload)
        results, index = [], {}

        for c in cands:
            cid = candidate_id_of(c)
            index[cid] = c
            t = topo.evaluate(self.devices, c)
            results.append(CandidateEvaluationResult(
                candidate_id=cid,
                node_ids=tuple(sorted({p.node_id for p in c.pods})),
                pods=tuple(PodPlacement(
                    replica_index=p.replica_index, node_id=p.node_id,
                    slots=tuple(SlotPlacement(g, pr, s) for g, pr, s in p.slots))
                    for p in c.pods),
                feasibility="feasible",
                fragmentation=FragmentationEval(
                    delta_frag=round(delta_frag(self.devices, c), 4)),
                topology=TopologyEval(
                    gpu_link_cost=t.gpu_link_cost, numa_cost=t.numa_cost,
                    nic_cost=t.nic_cost, inter_pod_cost=t.inter_pod_cost,
                    pod_pairs=t.pod_pairs, pairs=t.pairs,
                    calibrated=t.all_measured,
                    calibration_source=topo.calibration_state()),
                constraints=() if t.all_measured else
                    ("some link classes are interpolated, not measured",),
            ))

        total = len(results)
        truncated = False
        if req.max_candidates is not None and total > req.max_candidates:
            results = sorted(results, key=lambda r: r.fragmentation.delta_frag)
            results = results[:req.max_candidates]
            truncated = True

        self._pending[req.request_id] = {r.candidate_id: index[r.candidate_id]
                                         for r in results}

        return CandidateResponse(
            request_id=req.request_id,
            candidates=tuple(results),
            candidate_count=total,
            truncated=truncated,
            diagnostics={} if results else self._diagnose(req.workload),
            notes=("no final selection, no total score - combining axes is Scheduler policy",
                   "delta_frag is normalized by each node's own empty capacity"),
        )

    def _diagnose(self, w):
        d = {"not_ready": 0, "vendor_model": 0, "partition_type": 0,
             "memory": 0, "no_free_placement": 0}
        for dev in self.devices:
            if dev.state != "Ready":
                d["not_ready"] += 1
                continue
            if (w.vendor and dev.vendor not in w.vendor) or \
               (w.model and dev.model not in w.model):
                d["vendor_model"] += 1
                continue
            names = list(dev.partitions)
            if w.partition_type:
                names = [n for n in names if n in w.partition_type]
                if not names:
                    d["partition_type"] += 1
                    continue
            if w.whole_device:
                names = [n for n in names
                         if dev.partitions[n].units == dev.total_units]
            if w.memory_per_gpu is not None:
                names = [n for n in names
                         if dev.partitions[n].memory_gib >= w.memory_per_gpu]
                if not names:
                    d["memory"] += 1
                    continue
            if not any(dev.placements(n) for n in names):
                d["no_free_placement"] += 1

        by_node = group_by_node(self.devices)
        d["nodes_with_enough_gpus"] = sum(
            1 for devs in by_node.values() if len(devs) >= w.gpu_per_pod)
        d["nodes_total"] = len(by_node)
        d["hint"] = ("no node has enough GPUs for gpu_per_pod"
                     if d["nodes_with_enough_gpus"] == 0 else
                     "nodes exist but no device satisfies the GPU constraints")
        return d


    def reserve(self, selection):
        pending = self._pending.get(selection.request_id)
        if not pending:
            return ReservationResult(selection.request_id,
                                     selection.selected_candidate_id, False,
                                     "no candidate list for this request_id (expired or never queried)")
        cand = pending.get(selection.selected_candidate_id)
        if cand is None:
            return ReservationResult(selection.request_id,
                                     selection.selected_candidate_id, False,
                                     "candidate_id not part of this request")

        by_key = {(d.node_id, d.gpu_id): d for d in self.devices}
        for pod in cand.pods:
            for gpu_id, profile, start in pod.slots:
                dev = by_key[(pod.node_id, gpu_id)]
                if start not in dev.placements(profile):
                    return ReservationResult(
                        selection.request_id, selection.selected_candidate_id,
                        False, f"{pod.node_id}/{gpu_id} {profile}@{start} is already in use")

        self.devices = virtual_allocate(self.devices, cand)
        del self._pending[selection.request_id]
        return ReservationResult(
            selection.request_id, selection.selected_candidate_id, True, None,
            tuple((p.node_id, g, pr, s) for p in cand.pods for g, pr, s in p.slots))

    def release(self, placements):
        by_key = {(d.node_id, d.gpu_id): i for i, d in enumerate(self.devices)}
        for node_id, gpu_id, profile, start in placements:
            i = by_key[(node_id, gpu_id)]
            self.devices[i] = self.devices[i].free(profile, start)
        return self.pool_state()
