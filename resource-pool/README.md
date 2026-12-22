# GPU Resource Pool

Two separate implementations of the logical GPU resource pool. They share the same concepts but do not call each other.

| Part | Purpose | Main input | Main output |
|---|---|---|---|
| [`engine/`](engine/) | Candidate generation engine: manages physical GPUs and MIG instances as logical GPUs (LogicalGPUDevice) and computes allocation candidates | ResourceSlices, `nvidia-smi topo` (real cluster) or synthetic devices (mock) | Candidates, exclusion reasons, ΔFrag, topology evaluation, ResourceClaim |
| [`cluster/`](cluster/) | Cluster components: keep the `GpuResourcePool` status up to date and operate exclusive GPU/MIG reservations with an unchanged KAI scheduler | Nodes, Pods, ResourceSlices, ResourceClaims, KAI NodePool | `GpuResourcePool` status, read-only consoles, KAI decision records, reservations |
| [`experiments/`](experiments/) | Topology sensitivity experiments | GPU nodes | P2P bandwidth, ResNet-50 DDP and vLLM TP1/TP2 results |

Final selection and binding are done by the scheduler (KAI / Kubernetes DRA). Bin-packing scores come from the KAI scheduler and are not computed here.

## Processing stages

| Stage | Code | Status |
|---|---|---|
| Collection | `cluster/observer.py`, `engine/poolctl/sources.py` | Implemented |
| Common model | `engine/poolctl/core/model.py`, `cluster/pool_inventory.py` | Implemented for NVIDIA GPUs |
| Topology | `engine/poolctl/core/topology.py` | Initial implementation (NVLink / PCIe / NUMA / NIC) |
| Candidates and exclusion reasons | `engine/poolctl/core/allocator.py`, `cluster/reservation.py` (`candidates`) | Implemented |
| Fragmentation (ΔFrag) | `engine/poolctl/core/allocator.py` | Implemented |
| Reservation | `cluster/reservation.py`, `reservation_contract.py`, `reservation_status.py` | Exclusive GPU / MIG DRA reservation |
| GPU memory accounting | `cluster/gpu_memory_budget.py` | Read-only |
| Partition change cost | — | Not implemented |

## Engine

| Path | Description |
|---|---|
| `engine/poolctl/core/` | Core engine (no dependency on k8s or the scheduler) |
| ├ `model.py` | LogicalGPUDevice / WorkloadRequest / CandidateGPUSet |
| ├ `allocator.py` | Candidate generation · virtual allocation · ΔFrag |
| └ `topology.py` | GPU topology evaluation (GPU link · NUMA · NIC as separate axes) + TopologyPolicy |
| `engine/poolctl/interface/` | Scheduler-facing types · wire serialization · PoolManager |
| `engine/poolctl/adapters/` | Mock scheduler and DRA (ResourceClaim) adapters; `external.py` is a placeholder |
| `engine/poolctl/sources.py` | Resource collection (kubectl · nvidia-smi · ResourceSlice) |
| `engine/demo_*.py` | Step-by-step demos (E2E, sharing admission, topology, automatic ResourceClaim generation) |

### Key concepts
- **Fragmentation**: GPUs are still free, but cannot be used in the shape a request needs
- **ΔFrag**: the number of allocatable shapes lost when a candidate is virtually placed. Lower values block fewer future requests
- **Topology evaluation**: GPU link class (NVLink / PCIe / SYS), NUMA distance and NIC distance are reported per axis instead of being merged into one score.
  A policy (`TopologyPolicy`) sets their priority, and axes without data are not ranked (UNKNOWN)

### Usage

```bash
cd resource-pool/engine

python3 demo_interactive.py --source mock    --gpu-per-pod 2 --memory 40
python3 demo_interactive.py --source cluster --gpu-per-pod 2 --memory 40
python3 demo_interactive.py --source cluster --gpu-per-pod 1 --memory 20 --partitioned   # MIG

python3 demo_e2e.py               # Mock scheduler E2E
python3 demo_full_e2e.py          # candidate → ResourceClaim → real GPU binding
```

Requires Python 3.10+ and PyYAML. `--source cluster`, `demo.py`, `demo_e2e.py`, `demo_full_e2e.py`, `demo_sharing.py`, `demo_topology.py` and `test_topology.py` require kubectl access to a cluster; the cluster source reads ResourceSlices and runs `nvidia-smi` in GPU Operator Pods. `demo_full_e2e.py` creates ResourceClaims and Pods. `test_topology.py` takes the target node from the `TOPO_NODE` environment variable.

## Cluster components

| File | Role |
|---|---|
| `observer.py` | In-cluster observer; reads cluster objects and writes only the `GpuResourcePool` status subresource |
| `pool_console.py`, `pool_inventory.py` | Read-only pool projection used by the observer and the console |
| `pool_view.py` | Read-only console for the `GpuResourcePool` object |
| `reservation.py`, `reservation_contract.py`, `reservation_status.py` | Candidate listing with exclusion reasons and exclusive GPU / MIG DRA reservations using an unchanged KAI scheduler |
| `pool_decision.py`, `decision_cli.py`, `decision_collector.py`, `decision_archive.py`, `decision_trace.py` | Read-only capture of KAI scheduling decisions and Pod device allocation |
| `gpu_memory_budget.py` | Read-only GPU memory accounting from Kubernetes objects |
| `deploy/` | CRD, RBAC, Deployment and an example `GpuResourcePool` |

### Deploy

```bash
cd resource-pool/cluster
kubectl apply -f deploy/crd-gpuresourcepool.yaml -f deploy/rbac.yaml
kubectl -n gpu-pool-system create configmap gpu-resource-pool-observer-code \
  --from-file=observer.py --from-file=pool_console.py --from-file=pool_inventory.py \
  --from-file=reservation_contract.py --from-file=reservation_status.py --from-file=gpu_memory_budget.py
kubectl apply -f deploy/gpuresourcepool.yaml -f deploy/deployment.yaml
```

The observer expects a KAI `NodePool` named `default` and reads GPU memory usage (DCGM framebuffer metrics) from Prometheus at `PROMETHEUS_URL`.

### Console

```bash
export KUBECONFIG=~/.kube/config
python3 pool_view.py                     # GpuResourcePool status
python3 pool_console.py                  # pool projection from raw cluster objects
python3 reservation.py candidates        # candidates and exclusion reasons
python3 decision_cli.py <pod>            # KAI decision record for a Pod
```

`reservation.py` checks the target cluster before any action. Copy `cluster.example.json` to `cluster.json` and fill in the UIDs and spec digests of the target cluster objects. Mutating actions (`reserve`, `start`, `cancel`, `cleanup`) require `--execute`.

## Current status and follow-up

- The runtime engine (`src/grp_runtime/pool.py`) reads exported `GpuResourcePool` status from the cluster components.
- The engine and the cluster components are not connected. Using the `GpuResourcePool` status (assignment, owners, reservations, node flags) as engine input, and handing engine candidates to reservations, are follow-up work.
- The pool status does not include NVLink / NUMA / NIC information; topology evaluation uses the engine's own collection.

## Experiments

```bash
cd resource-pool/experiments
./reproduce.sh        # reproduction script
./run_resnet.sh       # ResNet-50 DDP (device-plugin path)
./run_resnet_dra.sh   # ResNet-50 DDP (DRA path)
./run_vllm.sh         # vLLM TP1/TP2
```

Replace the `nodeSelector` (`gpu-node-a`) in the job manifests with a node name from your cluster.
