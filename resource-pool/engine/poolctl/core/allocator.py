from dataclasses import replace
from itertools import combinations, product
from .model import PodAssignment, CandidateGPUSet


def group_by_node(devices):
    out = {}
    for d in devices:
        out.setdefault(d.node_id, []).append(d)
    return out


def _compatible(dev, req):
    if dev.state != "Ready":
        return False
    if req.vendor and dev.vendor not in req.vendor:
        return False
    if req.model and dev.model not in req.model:
        return False
    return True


def _usable_profiles(dev, req):
    names = []
    for name, p in dev.partitions.items():
        if req.partition_type and name not in req.partition_type:
            continue
        if req.whole_device and p.units != dev.total_units:
            continue
        if req.memory_per_gpu is not None and p.memory_gib < req.memory_per_gpu:
            continue
        names.append(name)
    return names


def _pod_options(node_devs, req):
    slots_per_dev = []
    for d in node_devs:
        if not _compatible(d, req):
            continue
        opts = [(d.gpu_id, p, s) for p in _usable_profiles(d, req)
                for s in d.admissible_placements(p, req)]
        if opts:
            slots_per_dev.append((d.gpu_id, opts))
    if len(slots_per_dev) < req.gpu_per_pod:
        return []
    out = []
    for chosen in combinations(range(len(slots_per_dev)), req.gpu_per_pod):
        for combo in product(*[slots_per_dev[i][1] for i in chosen]):
            out.append(tuple(combo))
    return out


def generate_candidates(devices, req, max_candidates=2000):
    if req.gpu_per_pod < 1 or req.replica < 1:
        return []

    per_node = {}
    for node, devs in group_by_node(devices).items():
        opts = _pod_options(devs, req)
        if opts:
            per_node[node] = opts

    pool = [(node, slots) for node, opts in per_node.items() for slots in opts]

    out = []
    for pick in combinations(range(len(pool)), req.replica):
        nodes = {pool[i][0] for i in pick}
        if not req.allow_multi_node and len(nodes) > 1:
            continue
        used = set()
        ok = True
        for i in pick:
            for gpu_id, _, _ in pool[i][1]:
                k = (pool[i][0], gpu_id)
                if k in used:
                    ok = False
                    break
                used.add(k)
            if not ok:
                break
        if not ok:
            continue
        out.append(CandidateGPUSet(tuple(
            PodAssignment(r, pool[i][0], pool[i][1]) for r, i in enumerate(pick))))
        if len(out) >= max_candidates:
            break
    return out


def virtual_allocate(devices, candidate, req=None, workload_id=None):
    from .model import Allocation
    idx = {(d.node_id, d.gpu_id): i for i, d in enumerate(devices)}
    out = list(devices)
    for pod in candidate.pods:
        for gpu_id, profile, start in pod.slots:
            i = idx[(pod.node_id, gpu_id)]
            if req is None:
                dev = out[i]
                if (profile, start) in dev.partition_devices:
                    out[i] = dev.with_allocation(Allocation(
                        workload_id="virtual", profile=profile, placement=start,
                        exclusive=True))
                else:
                    out[i] = dev.place(profile, start)
            else:
                out[i] = out[i].with_allocation(Allocation(
                    workload_id=workload_id or req.workload_id or "workload",
                    profile=profile, placement=start,
                    memory_gib=req.memory_per_gpu or 0.0,
                    compute_share=req.compute_share or 0.0,
                    tenant=req.tenant,
                    exclusive=(req.sharing_mode == "exclusive")))
    return out


def node_shapes(node_devs):
    profs = set()
    for d in node_devs:
        profs |= set(d.partitions)
    return [(n, p) for n in range(1, len(node_devs) + 1) for p in sorted(profs)]


def node_capacity(node_devs, n, profile):
    caps = [d.capacity(profile) for d in node_devs]
    j = 0
    while sum(min(c, j + 1) for c in caps) >= (j + 1) * n:
        j += 1
    return j


def node_weighted_capacity(node_devs):
    total = 0
    for n, p in node_shapes(node_devs):
        units = next((d.partitions[p].units for d in node_devs if p in d.partitions), 0)
        total += node_capacity(node_devs, n, p) * n * units
    return total


_EMPTY_CACHE = {}


def _empty_capacity(node_devs):
    key = tuple(sorted(d.model for d in node_devs))
    if key not in _EMPTY_CACHE:
        empty = [replace(d, allocations=(),
                         used=(d.used if d.partition_devices else frozenset()))
                 for d in node_devs]
        _EMPTY_CACHE[key] = node_weighted_capacity(empty)
    return _EMPTY_CACHE[key] or 1


def delta_frag(devices, candidate, normalize=True):
    before = group_by_node(devices)
    after = group_by_node(virtual_allocate(devices, candidate))
    touched = {pod.node_id for pod in candidate.pods}
    total = 0.0
    for node in touched:
        d = node_weighted_capacity(before[node]) - node_weighted_capacity(after[node])
        total += d / _empty_capacity(before[node]) if normalize else d
    return total


def pick_min_frag(devices, candidates):
    scored = [(delta_frag(devices, c), c) for c in candidates]
    return min(scored, key=lambda x: x[0]) if scored else (None, None)


def explain_combinations(devices, req, limit=40):
    rows = []
    for combo in combinations(devices, req.gpu_per_pod):
        checks, ok = [], True

        same_node = len({d.node_id for d in combo}) == 1
        checks.append(("same node", same_node,
                       None if same_node else
                       "POD_CANNOT_SPAN_NODES (a pod cannot span nodes)"))
        ok &= same_node

        for d in combo:
            r = d.state == "Ready"
            checks.append((f"{d.gpu_id} usable (Ready)", r,
                           None if r else f"STATE_{d.state.upper()}"))
            ok &= r

            c = _compatible(d, req)
            checks.append((f"{d.gpu_id} vendor/model compatible", c,
                           None if c else "INCOMPATIBLE_VENDOR_OR_MODEL"))
            ok &= c

            profs = _usable_profiles(d, req) if c else []
            has = bool(profs)
            why = None
            if not has:
                if req.whole_device:
                    why = "NO_WHOLE_DEVICE_PROFILE"
                elif req.memory_per_gpu is not None:
                    why = f"MEMORY_LT_{req.memory_per_gpu}GiB"
                else:
                    why = "NO_USABLE_PROFILE"
            checks.append((f"{d.gpu_id} has a matching shape", has, why))
            ok &= has

            adm, why2 = False, "NO_ADMISSIBLE_PLACEMENT"
            for p in profs:
                for st in sorted(set(d.partitions[p].placements) |
                                 {a.placement for a in d.allocations if a.profile == p}):
                    good, reason = d.can_admit(p, st, req)
                    if good:
                        adm, why2 = True, None
                        break
                    why2 = reason
                if adm:
                    break
            label = ("free placement" if req.sharing_mode == "exclusive"
                     else "admissible (sharing)")
            checks.append((f"{d.gpu_id} {label}", adm, why2))
            ok &= adm

        rows.append({
            "gpus": tuple(d.key for d in combo),
            "accepted": ok,
            "checks": checks,
            "reject_reason": next((r for _, p, r in checks if not p and r), None),
        })
        if len(rows) >= limit:
            break
    return rows


def frag_breakdown(devices, candidate):
    before = group_by_node(devices)
    after = group_by_node(virtual_allocate(devices, candidate))
    out = {}
    for node in {p.node_id for p in candidate.pods}:
        rows = []
        for n, prof in node_shapes(before[node]):
            b = node_capacity(before[node], n, prof)
            a = node_capacity(after[node], n, prof)
            if b or a:
                units = next((d.partitions[prof].units
                              for d in before[node] if prof in d.partitions), 0)
                rows.append({"shape": f"{n}x{prof}", "before": b, "after": a,
                             "delta": a - b, "weight": n * units})
        out[node] = {
            "rows": rows,
            "weighted_before": node_weighted_capacity(before[node]),
            "weighted_after": node_weighted_capacity(after[node]),
            "empty_capacity": _empty_capacity(before[node]),
        }
    return out
