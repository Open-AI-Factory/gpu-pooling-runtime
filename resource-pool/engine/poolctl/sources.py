import json
import re
import subprocess
from dataclasses import replace
from .core.model import LogicalGPUDevice, Partition

ANSI = re.compile(r"\x1b\[[0-9;]*m")


HARDWARE = {
    "NVIDIA-RTX-A6000": dict(
        total_units=1,
        partitions=[Partition("full", 1, (0,), 47.99)],
    ),
    "NVIDIA-RTX-PRO-6000-Blackwell-Server-Edition": dict(
        total_units=12,
        partitions=[
            Partition("1g.24gb", 3, (0, 3, 6, 9), 23.62),
            Partition("2g.48gb", 6, (0, 6), 47.38),
            Partition("4g.96gb", 12, (0,), 95.00),
        ],
    ),
}


def _device(node_id, gpu_id, model_key, runtime, state="Ready", sharing_mode="none"):
    hw = HARDWARE[model_key]
    return LogicalGPUDevice(
        node_id=node_id, gpu_id=gpu_id, vendor="NVIDIA",
        model=model_key, runtime=runtime, state=state,
        total_units=hw["total_units"],
        partitions={p.name: p for p in hw["partitions"]},
        sharing_mode=sharing_mode,
    )


def parse_topo_matrix(text):
    lines = [ANSI.sub("", l).rstrip() for l in text.splitlines()]
    header = None
    out = {}
    for line in lines:
        cols = [c.strip() for c in line.split("\t") if c.strip() != ""]
        if not cols:
            continue
        if header is None:
            if cols[0].startswith("GPU") and "Affinity" in line:
                header = [c for c in cols if re.fullmatch(r"(GPU|NIC)\d+", c)]
            continue
        if not cols[0].startswith("GPU"):
            continue
        name, rest = cols[0], cols[1:]
        links, nic = {}, {}
        for peer, val in zip(header, rest):
            if peer == name or val == "X":
                continue
            (nic if peer.startswith("NIC") else links)[peer] = val
        numa = None
        for v in rest[len(header):]:
            if v.isdigit():
                numa = int(v)
                break
        out[name] = {"links": links, "nic": nic, "numa": numa}
    return out


def _topo_for_node(node_name):
    q = subprocess.run(
        ["kubectl", "get", "pods", "-n", "gpu-operator", "-o", "json",
         "--field-selector", f"spec.nodeName={node_name}"],
        capture_output=True, text=True, timeout=60)
    names = [p["metadata"]["name"] for p in json.loads(q.stdout).get("items", [])
             if p["status"].get("phase") == "Running"]
    pods = ([n for n in names if n.startswith("nvidia-device-plugin")] +
            [n for n in names if n.startswith("gpu-feature-discovery")] +
            [n for n in names if n.startswith("nvidia-operator-validator")])
    if not pods:
        return {}, {}, {}
    ex = ["kubectl", "exec", "-n", "gpu-operator", pods[0], "--"]
    topo = subprocess.run(ex + ["nvidia-smi", "topo", "-m"],
                          capture_output=True, text=True, timeout=60).stdout
    slit = subprocess.run(
        ex + ["sh", "-c",
              'for d in /sys/devices/system/node/node*/distance; do '
              'echo "$d: $(cat $d)"; done'],
        capture_output=True, text=True, timeout=60).stdout
    bus = subprocess.run(ex + ["nvidia-smi", "--query-gpu=index,pci.bus_id",
                               "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=60).stdout
    buses = {f"GPU{l.split(',')[0].strip()}": l.split(',')[1].strip()
             for l in bus.splitlines() if ',' in l}
    return parse_topo_matrix(topo), buses, parse_numa_distance(slit)


def parse_numa_distance(text):
    out = {}
    for line in text.splitlines():
        if "/node" not in line or ":" not in line:
            continue
        path, vals = line.split(":", 1)
        m = re.search(r"node(\d+)/distance", path)
        if not m:
            continue
        src = int(m.group(1))
        out[src] = {i: int(v) for i, v in enumerate(vals.split()) if v.isdigit()}
    return out


def collect_cluster_snapshot():
    raw = subprocess.run(["kubectl", "get", "nodes", "-o", "json"],
                         capture_output=True, text=True, timeout=60)
    nodes = json.loads(raw.stdout)["items"]
    devices = []
    for n in nodes:
        labels = n["metadata"]["labels"]
        name = n["metadata"]["name"]
        product = labels.get("nvidia.com/gpu.product")
        count = int(n["status"]["capacity"].get("nvidia.com/gpu", 0))
        if not product or count == 0:
            continue
        if product not in HARDWARE:
            print(f"  [warn] GPU not in catalog: {product} - skipped (needs hardware probe)")
            continue
        driver = ".".join(filter(None, [
            labels.get("nvidia.com/cuda.driver.major"),
            labels.get("nvidia.com/cuda.driver.minor"),
            labels.get("nvidia.com/cuda.driver.rev")]))
        ready = any(c["type"] == "Ready" and c["status"] == "True"
                    for c in n["status"]["conditions"])
        topo, buses, slit = _topo_for_node(name)
        for i in range(count):
            gid = f"GPU{i}"
            d = _device(name, gid, product, driver,
                        "Ready" if ready else "Unavailable",
                        sharing_mode=labels.get("nvidia.com/gpu.sharing-strategy", "none"))
            t = topo.get(gid)
            if t:
                d = replace(d, numa_node=t["numa"], links=t["links"],
                            nic_affinity=t["nic"], pcie_bus=buses.get(gid),
                            numa_distances=slit.get(t["numa"], {}))
            devices.append(d)
    return devices


def generate_synthetic_snapshot(spec, prefix="synthetic-node"):
    devices, seq = [], 0
    for n_nodes, gpus_per_node, model_key in spec:
        for _ in range(n_nodes):
            node = f"{prefix}-{seq}"
            seq += 1
            for g in range(gpus_per_node):
                devices.append(_device(node, f"GPU{g}", model_key, "synthetic"))
    return devices


REAL_CLUSTER_SHAPE = [(1, 2, "NVIDIA-RTX-A6000"),
                      (1, 1, "NVIDIA-RTX-PRO-6000-Blackwell-Server-Edition")]


def scaled_real_cluster(k):
    return generate_synthetic_snapshot(
        [(k, 2, "NVIDIA-RTX-A6000"),
         (k, 1, "NVIDIA-RTX-PRO-6000-Blackwell-Server-Edition")])


def synthetic_node_topology(devices, node_id, islands=2, numa_domains=2,
                            numa_layout="block"):
    idx = [i for i, d in enumerate(devices) if d.node_id == node_id]
    n = len(idx)
    slit = {a: {b: (10 if a == b else 21) for b in range(numa_domains)}
            for a in range(numa_domains)}
    if n < 2:
        for i in idx:
            out_d = replace(devices[i], numa_node=devices[i].numa_node or 0,
                            numa_distances=slit.get(devices[i].numa_node or 0, {}))
            devices = devices[:i] + [out_d] + devices[i+1:]
        return devices
    out = list(devices)
    isl = {devices[i].gpu_id: k * islands // n for k, i in enumerate(idx)}
    if numa_layout == "interleave":
        numa = {devices[i].gpu_id: k % numa_domains for k, i in enumerate(idx)}
    else:
        numa = {devices[i].gpu_id: k * numa_domains // n for k, i in enumerate(idx)}
    for i in idx:
        me = devices[i].gpu_id
        links = {}
        for j in idx:
            peer = devices[j].gpu_id
            if peer == me:
                continue
            if isl[peer] == isl[me]:
                links[peer] = "NV4"
            elif numa[peer] == numa[me]:
                links[peer] = "NODE"
            else:
                links[peer] = "SYS"
        out[i] = replace(devices[i], links=links, numa_node=numa[me],
                         numa_distances=slit.get(numa[me], {}))
    return out


def synthetic_cluster_with_topology(n_nodes, gpus_per_node, model_key,
                                    islands=2, numa_domains=2, numa_layout="block",
                                    prefix="synthetic-node"):
    devs = generate_synthetic_snapshot([(n_nodes, gpus_per_node, model_key)], prefix)
    for node in sorted({d.node_id for d in devs}):
        devs = synthetic_node_topology(devs, node, islands, numa_domains, numa_layout)
    return devs


def _slices():
    raw = subprocess.run(["kubectl", "get", "resourceslices", "-o", "json"],
                         capture_output=True, text=True, timeout=60)
    return json.loads(raw.stdout).get("items", [])


def collect_from_resourceslices():
    gpus = {}
    for sl in _slices():
        node = sl["spec"].get("nodeName")
        for d in sl["spec"].get("devices", []):
            a = {k: list(v.values())[0] for k, v in (d.get("attributes") or {}).items()}
            cap = {k: (v.get("value") if isinstance(v, dict) else v)
                   for k, v in (d.get("capacity") or {}).items()}
            parent = a.get("parentUUID") or a.get("uuid")
            g = gpus.setdefault((node, parent), {
                "node": node, "uuid": parent, "model": a.get("productName"),
                "runtime": a.get("driverVersion"), "numa": a.get("resource.kubernetes.io/numaNode"),
                "pcie": a.get("resource.kubernetes.io/pciBusID"),
                "whole": None, "migs": []})
            if a.get("type") == "mig":
                slices = sorted(int(k.replace("memorySlice", ""))
                                for k in cap if k.startswith("memorySlice"))
                g["migs"].append({"name": d["name"], "uuid": a.get("uuid"),
                                  "profile": a.get("profile"),
                                  "placement": slices[0] if slices else None,
                                  "units": len(slices)})
            else:
                g["whole"] = d["name"]

    devices, per_node = [], {}
    for (node, uuid), g in sorted(gpus.items()):
        model_key = (g["model"] or "").replace(" ", "-")
        if model_key not in HARDWARE:
            print(f"  [warn] GPU not in catalog: {g['model']} - skipped")
            continue
        idx = per_node.setdefault(node, 0)
        per_node[node] += 1
        d = _device(node, f"GPU{idx}", model_key, g["runtime"] or "")
        used, pdevs = set(), {}
        for m in g["migs"]:
            if m["placement"] is None:
                continue
            used |= set(range(m["placement"], m["placement"] + m["units"]))
            pdevs[(m["profile"], m["placement"])] = {"name": m["name"], "uuid": m["uuid"]}
        devices.append(replace(
            d, uuid=uuid, dra_device=g["whole"], partition_devices=pdevs,
            used=frozenset(used),
            numa_node=int(g["numa"]) if g["numa"] is not None else None,
            pcie_bus=g["pcie"]))
    return devices


def collect_hybrid():
    devs = collect_from_resourceslices()
    by_node = {}
    for d in devs:
        by_node.setdefault(d.node_id, []).append(d)
    out = []
    for node, group in by_node.items():
        topo, buses, slit = _topo_for_node(node)
        for i, d in enumerate(group):
            t = topo.get(f"GPU{i}")
            out.append(replace(d,
                               links=t["links"] if t else {},
                               nic_affinity=t["nic"] if t else {},
                               numa_distances=slit.get(d.numa_node, {}) if slit else {}))
    return out
