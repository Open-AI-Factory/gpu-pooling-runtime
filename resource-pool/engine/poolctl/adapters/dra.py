GPU_CLASS = "gpu.nvidia.com"
MIG_CLASS = "mig.nvidia.com"
ATTR_DOMAIN = "gpu.nvidia.com"


class DRAMappingError(Exception):
    pass


def _slot_uuid(dev, profile, placement):
    key = (profile, placement)
    if key in dev.partition_devices:
        return dev.partition_devices[key]["uuid"], MIG_CLASS
    if dev.uuid:
        return dev.uuid, GPU_CLASS
    raise DRAMappingError(
        f"no DRA device matches {profile}@{placement} on {dev.key}. "
        f"Check that devices were collected via collect_from_resourceslices()")


def to_resource_claim(devices, candidate, name, namespace="default"):
    by_key = {(d.node_id, d.gpu_id): d for d in devices}
    requests, mapping = [], []
    for pod in candidate.pods:
        for i, (gpu_id, profile, placement) in enumerate(pod.slots):
            dev = by_key[(pod.node_id, gpu_id)]
            uuid, cls = _slot_uuid(dev, profile, placement)
            rname = f"r{pod.replica_index}-{i}"
            requests.append({
                "name": rname,
                "exactly": {
                    "deviceClassName": cls,
                    "allocationMode": "ExactCount",
                    "count": 1,
                    "selectors": [{"cel": {
                        "expression": f'device.attributes["{ATTR_DOMAIN}"].uuid == "{uuid}"'
                    }}],
                },
            })
            mapping.append({"request": rname, "node": pod.node_id, "gpu": gpu_id,
                            "profile": profile, "placement": placement,
                            "uuid": uuid, "device_class": cls})
    return {
        "apiVersion": "resource.k8s.io/v1",
        "kind": "ResourceClaim",
        "metadata": {"name": name, "namespace": namespace,
                     "annotations": {"keti.re.kr/candidate-id": candidate_id(candidate)}},
        "spec": {"devices": {"requests": requests}},
    }, mapping


def candidate_id(candidate):
    from ..interface.types import candidate_id_of
    return candidate_id_of(candidate)


def pod_claim_refs(name, container_name="main"):
    return {
        "resourceClaims": [{"name": "g", "resourceClaimName": name}],
        "containerResources": {"claims": [{"name": "g"}]},
    }


def describe(mapping):
    lines = [f"  {'request':<10}{'node':<22}{'gpu':<7}{'profile':<10}{'place':>6}  class / uuid"]
    for m in mapping:
        lines.append(f"  {m['request']:<10}{m['node']:<22}{m['gpu']:<7}"
                     f"{m['profile']:<10}{m['placement']:>6}  {m['device_class']}"
                     f" / {m['uuid'][:28]}...")
    return "\n".join(lines)
