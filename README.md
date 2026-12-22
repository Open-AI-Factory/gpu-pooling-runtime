# GPU Pooling Runtime

GPU resource pooling and runtime engine prototypes for AI workloads on Kubernetes GPU clusters.

| Part | Path | Role | Status |
|---|---|---|---|
| Resource pool engine | [`resource-pool/engine/`](resource-pool/engine/) | Logical GPU model (physical GPU and MIG), candidate generation with exclusion reasons, fragmentation (ΔFrag) and topology evaluation | Prototype, demos on mock and real clusters |
| Resource pool cluster components | [`resource-pool/cluster/`](resource-pool/cluster/) | In-cluster observer that maintains the `GpuResourcePool` status, read-only consoles, KAI decision records and exclusive DRA reservation console | Running prototype on a test cluster |
| Runtime engine | `src/grp_runtime/` | Execution plans for training workloads and GPU reconfiguration while they run (Safe Point → checkpoint → restart → resume) | Prototype |

See [`resource-pool/README.md`](resource-pool/README.md) for the resource pool parts.

### How the parts are connected today

```
GpuResourcePool status ──(exported snapshot, load_pool)──► runtime engine planner
  (resource-pool/cluster)                                   (src/grp_runtime/pool.py)

resource-pool/engine  ── not connected to the two above
```

- The runtime engine reads an exported `GpuResourcePool` object through `load_pool()` in `pool.py`. Devices with node flags or without an unassigned unit are excluded, the pool version is derived from `status.sourceVersions`, and an expired status is rejected (`PoolSnapshotStale`).
- The resource pool engine and the cluster components are separate implementations. The engine reads ResourceSlices directly and does not use the `GpuResourcePool` status, and the cluster components do not call the engine. Feeding the pool status into the engine is follow-up work.
- Placement is decided by the KAI scheduler. Bin-packing scores are computed by KAI; the cluster components only record KAI decisions.

## Runtime engine

A runtime engine control prototype that changes the GPU configuration of a training workload while it is running.
It takes an execution request through **ExecutionPlan generation → placement → execution**, and when a RuntimeAction arrives it handles
**Safe Point → checkpoint → restart with the new configuration → resume**, recording the result in the status.

| Component | Code |
|---|---|
| Execution Plan Controller | `intake.py` (request validation → requirement analysis → DP/TP/PP decision → ExecutionPlan creation and registration), `planner.py`, `k8s/execution_plan.py` |
| Runtime Action Controller | `controller.py` (state transitions), `operator.py` (kopf watch · sequential processing · duplicate suppression) |
| Adapter Manager · Registry | `adapters/__init__.py` (capability declaration, adapter selection) |
| Runtime Adapter | `adapters/` mock · local (single process) · torchrun (multi-process) · k8s (rank Pods) |
| Runtime Agent | `agent/hook.py` (hook added to training code), `agent/channel.py` (file · ConfigMap channel) |
| Resource pool interface | `pool.py` (candidate · snapshot interface, mock snapshots and exported `GpuResourcePool` status) |
| Service recovery | `recovery/` (partial reconfiguration based on a component dependency graph) |
| CLI | `cli.py` (`run` / `plan`), `keticti.py` (`runtime agents/watch`, `plan create/request`, `quota set`) |

## Layout

| Directory | Description |
|---|---|
| `resource-pool/` | Resource pool engine, cluster components and topology experiments |
| `src/grp_runtime/` | Source code |
| `scenarios/runtime-action/` | RuntimeAction scenarios (scale down · scale up · deadline exceeded · reconfiguration failure · no feasible plan) |
| `scenarios/execution-plan/` | ExecutionPlan examples |
| `scenarios/plan-request/` | Execution request (PlanRequest) examples — normal · pinned GPUs · invalid input · insufficient resources · version mismatch |
| `scenarios/recovery/` | Service definitions · recovery requests |
| `workloads/` | DDP training workload with the hook applied, and its profiling values |
| `experiments/` | Training result comparison before/after reconfiguration |
| `mock/` | Mock resource pool snapshots |
| `deploy/` | CRDs · RBAC, WSL · Kind setup, operator launcher, scenario scripts |
| `tests/` | Automated tests |

## State transitions

```
Accepted     request validated
Preparing    preparation=Ready       execution plan created, agent connected and isolation values matched (ReadyToRun)
Checkpoint   serviceConfig=Valid     Safe Point reached, checkpoint saved and verified (size, digest)
Reconfigure  restart=Running         restarted with the new configuration (mode=restart)
Succeeded    ready=true response=OK  agent reconnected, isolation values matched, training progressing after restart

Aborted      reason=… previous=…
  failure before change → previous=Kept     (InvalidSpec / InvalidAction / WorkloadNotFound / InsufficientResources /
                                             NoFeasiblePlan / AdapterRejected / PreparationTimeout / CheckpointInvalid / DuplicateRequest)
  failure after change  → previous=Restored (ReconfigureFailed, previous configuration restored) / Lost (restore failed)
```

`safePolicy.timeoutSeconds` is the preparation deadline before the change (Preparing + Checkpoint). When it is exceeded, the action ends with `PreparationTimeout` and the existing configuration is kept.

## Installation

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev,k8s]" numpy
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128   # for GPU runs
```

## Local runs

```bash
python -m grp_runtime plan scenarios/runtime-action/ra-scaledown-mock.yaml        # candidate combinations and selection reason
python -m grp_runtime run  scenarios/runtime-action/ra-scaledown-mock.yaml        # run the state transitions
python -m grp_runtime run  scenarios/runtime-action/ra-scaledown-local-gpu.yaml   # real GPU
python -m grp_runtime run  scenarios/runtime-action/ra-scaledown-torchrun.yaml    # torchrun DDP (Linux/WSL)
python -m pytest -q
```

Results are written to `runs/<name>/status.yaml` (final status) and `runs/<name>/events.jsonl` (per-phase records).

## Runtime Hook

Adding a few lines to the training code enables Safe Point · checkpoint · resume (see `workloads/train_ddp.py`).

```python
from grp_runtime.agent import RuntimeHook

hook = RuntimeHook()
start = hook.restore(model, optimizer)
for step in range(start, max_steps):
    ...
    if hook.step_end(step + 1, model, optimizer, loss=loss.item()):
        break
```

- Rank 0 reads the request and shares it with `all_reduce`, so all ranks stop at the same step. Rank 0 saves, then all ranks exit after a `barrier`
- Reconfiguration relaunches torchrun with the new world size and resumes from the checkpoint
- Checkpoints are stored in a folder per RuntimeAction, and only the latest `GRP_CKPT_KEEP` (default 3) are kept per folder

## Planner memory check

```
memory per rank = (weights + gradients + optimizer) ÷ (TP×PP) + (global batch ÷ DP) × activation per sample ÷ PP
check: memory per rank × ranks sharing the same physical GPU ≤ physical GPU memory × 0.9
```

Among the combinations that fit in memory, the one with the smallest model split (TP×PP) is chosen. When a split is needed, TP is preferred on a single node with a fast interconnect (NVLink), and PP otherwise.

## Kubernetes (multi-node Kind)

```bash
bash deploy/setup-wsl.sh                  # install Docker Engine · kubectl · kind (WSL Ubuntu)
bash deploy/kind-up.sh                    # build image · create cluster · register CRDs/RBAC
bash deploy/operator.sh start             # start the operator (logs: bash deploy/operator.sh log)

kubectl apply -f scenarios/plan-request/pr-train-kind.yaml   # execution request → ExecutionPlan → placement → rank Pods
kubectl get planrequest
kubectl get executionplan

keticti runtime agents train              # agent connection · isolation value comparison
keticti runtime watch                     # RuntimeAction progress
keticti plan request scenarios/plan-request/pr-train-kind.yaml   # generate a plan only, no cluster needed
```

`deploy/slide15-scenario.sh` reproduces the whole flow in `setup` / `resize` / `timeout` / `restore` / `dup` / `request` / `reset` steps,
and `deploy/capture-scenario.sh all` saves the output of each step to `runs/capture/<timestamp>/`.

## Service recovery

```
image ───────────────┐
volume ── model ─────┤
config ──────────────┼── runtime ── endpoint
gpu ─────────────────┘
```

At deployment, the configuration of each component is recorded in `record.json`. When a recovery request arrives, every component is diagnosed,
and only the faulty components and the components that depend on them are rebuilt, in dependency order. If nothing is faulty, nothing is rebuilt (`NO_FAULT_FOUND`).

```
Received → Diagnosing → Reacquiring → Restarting → Verifying → Recovered
   ├─ same requestId → Duplicate
   └─ recovery already running for the same service → Merged
```

```bash
python -m grp_runtime svc-deploy    scenarios/recovery/svc-mlp-serve-local.yaml
python -m grp_runtime svc-fail      scenarios/recovery/svc-mlp-serve-local.yaml runtime
python -m grp_runtime recover       scenarios/recovery/rr-detector-runtime.yaml scenarios/recovery/rr-pipeline-runtime.yaml
python -m grp_runtime recover-bench scenarios/recovery/svc-mlp-serve-local.yaml
python -m grp_runtime svc-stop      scenarios/recovery/svc-mlp-serve-local.yaml
```

## Performance evaluation

Performance indicators (for example, cluster throughput improvement) were measured separately with an evaluation tool that runs a baseline configuration and a configuration with KETI modules applied under the same workloads and compares the results. The evaluation tool, the module versions used at measurement time and the measurement records are managed outside this repository.
