"""Single executable contract shared by reservation submission and observation."""
import sys
from pathlib import Path

try:
    from gpu_memory_budget import quantity_bytes
except ModuleNotFoundError as exc:
    if exc.name != 'gpu_memory_budget':
        raise
    # Deployed modules are flat; only the workspace needs this source path.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'gpu-memory-quota'))
    from gpu_memory_budget import quantity_bytes

IMAGE='docker.io/pytorch/pytorch@sha256:7b324d212a4450795b49edba9949b7cdc72429148a64e974334bfe5774d51385'
TEMPLATES={'gpu':'argo-dra-whole-1','mig':'pool-reservation-mig-1','compute':'pool-reservation-compute-8g-1'}
MIG_PROBE='cuda-driver-uuid-v2'
MIG_REQUEST={'name':'gpu','exactly':{'deviceClassName':'mig.nvidia.com','allocationMode':'ExactCount','count':1,
    'selectors':[{'cel':{'expression':'device.attributes["gpu.nvidia.com"].type == "mig"'}}]}}
COMPUTE_DEVICE_CLASS='pool.gpu.nvidia.com'
COMPUTE_DEVICE_CLASS_SPEC={'selectors':[{'cel':{'expression':
    'device.driver == "gpu.nvidia.com" && (device.attributes["gpu.nvidia.com"].type == "gpu" || device.attributes["gpu.nvidia.com"].type == "mig")'}}]}
COMPUTE_REQUEST={'name':'gpu','exactly':{'deviceClassName':COMPUTE_DEVICE_CLASS,'allocationMode':'ExactCount','count':1,
    'selectors':[{'cel':{'expression':
        '(device.attributes["gpu.nvidia.com"].type == "gpu" || device.attributes["gpu.nvidia.com"].type == "mig") && device.capacity["gpu.nvidia.com"].memory.compareTo(quantity("8Gi")) >= 0'}}]}}


def template_for_kind(kind):
    if kind not in TEMPLATES:
        raise ValueError('Reservation kind must be gpu, mig or compute')
    return TEMPLATES[kind]


def validate_mig_claim(spec):
    """One explicit exclusive MIG request, without sharing/runtime overrides."""
    if spec != {'devices':{'requests':[MIG_REQUEST]}}:
        raise ValueError('Unexpected exclusive MIG Claim contract')


def validate_compute_claim(spec):
    """One exclusive GPU-or-MIG device with an advertised minimum of 8 GiB."""
    if (spec != {'devices':{'requests':[COMPUTE_REQUEST]}} or
            type(spec['devices']['requests'][0]['exactly']['count']) is not int):
        raise ValueError('Unexpected exclusive compute Claim contract')


def validate_compute_device_class(spec):
    if spec != COMPUTE_DEVICE_CLASS_SPEC:
        raise ValueError('Unexpected compute DeviceClass contract')


def compute_capacity_ok(device):
    try:
        return quantity_bytes(device.get('capacity', {}).get('memory', {}).get('value')) >= 8 * 1024 ** 3
    except (ValueError, TypeError, AttributeError):
        return False


def cuda_for_probe(kind, probe=None):
    if kind == 'compute':
        if probe == MIG_PROBE:
            return CUDA_DRIVER_UUID
        raise ValueError('Unexpected reservation CUDA probe version')
    if probe is None:
        return CUDA
    if kind == 'mig' and probe == MIG_PROBE:
        return CUDA_DRIVER_UUID
    raise ValueError('Unexpected reservation CUDA probe version')

GATE=r'''import datetime as dt,json,os,pathlib,sys,time
root=pathlib.Path(os.environ.get('CONTROL_DIR','/pool-control'))
expiry=dt.datetime.fromisoformat(os.environ['EXPIRES_AT'].replace('Z','+00:00')).timestamp()
remaining=min(float(os.environ['RESERVATION_TTL']),expiry-time.time())
deadline=time.monotonic()+max(0,remaining)
print(json.dumps({'event':'reserved-gate','podUid':os.environ['POD_UID'],'expiresAt':os.environ['EXPIRES_AT']}),flush=True)
while True:
 if time.time()>=expiry or time.monotonic()>=deadline:
  print(json.dumps({'event':'expired'}),flush=True);sys.exit(124)
 signal=root/'start.json'
 if signal.exists():
  try:
   value=json.loads(signal.read_text())
   if value!={'podUid':os.environ['POD_UID']}:raise ValueError('UID mismatch')
  except Exception:
   print(json.dumps({'event':'invalid-start-signal'}),flush=True);sys.exit(125)
  if time.time()>=expiry or time.monotonic()>=deadline:sys.exit(124)
  print(json.dumps({'event':'start-accepted','podUid':os.environ['POD_UID']}),flush=True);sys.exit(0)
 time.sleep(0.2)
'''

SIGNAL=r'''import datetime as dt,json,os,pathlib,sys
if sys.argv[1]!=os.environ['POD_UID']:raise RuntimeError('Pod UID changed')
expiry=dt.datetime.fromisoformat(os.environ['EXPIRES_AT'].replace('Z','+00:00'))
if dt.datetime.now(dt.timezone.utc)>=expiry:raise RuntimeError('Reservation expired')
root=pathlib.Path(os.environ.get('CONTROL_DIR','/pool-control'))
# Atomic rename keeps the gate from reading a partial JSON file; the exclusive
# intent file prevents concurrent or repeated start requests from succeeding.
with (root/'start.intent').open('x') as f:
 json.dump({'podUid':sys.argv[1]},f);f.flush();os.fsync(f.fileno())
os.link(str(root/'start.intent'),str(root/'start.json'))
print('Start signal delivered; query status for actual execution.')
'''

CUDA=r'''import json,torch,time,os
assert torch.cuda.is_available() and torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0)
x=torch.ones(16*1024*1024,device='cuda',dtype=torch.float32)
assert float(x.sum().item())==16777216.0
torch.cuda.synchronize()
print(json.dumps({'event':'cuda-pass','node':os.environ['NODE_NAME'],'podUid':os.environ['POD_UID'],'uuid':str(p.uuid),'bufferBytes':67108864,'sum':16777216.0}),flush=True)
time.sleep(int(os.environ['RUN_SECONDS']))
del x;torch.cuda.empty_cache();torch.cuda.synchronize()
print(json.dumps({'event':'completed'}),flush=True)
'''

# Keep CUDA byte-for-byte for already submitted Pods and the whole-GPU path.
# cudaDeviceProp.uuid (exposed by PyTorch) may identify the parent on MIG.
CUDA_DRIVER_UUID=r'''import ctypes,json,torch,time,os,uuid
assert torch.cuda.is_available() and torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0)
driver=ctypes.CDLL('libcuda.so.1')
assert driver.cuInit(0)==0
device=ctypes.c_int()
assert driver.cuDeviceGet(ctypes.byref(device),0)==0
identifier=(ctypes.c_ubyte*16)()
assert driver.cuDeviceGetUuid_v2(ctypes.byref(identifier),device)==0
actual_uuid=str(uuid.UUID(bytes=bytes(identifier)))
x=torch.ones(16*1024*1024,device='cuda',dtype=torch.float32)
assert float(x.sum().item())==16777216.0
torch.cuda.synchronize()
print(json.dumps({'event':'cuda-pass','node':os.environ['NODE_NAME'],'podUid':os.environ['POD_UID'],'uuid':actual_uuid,'uuidSource':'cuDeviceGetUuid_v2','torchUuid':str(p.uuid),'bufferBytes':67108864,'sum':16777216.0}),flush=True)
time.sleep(int(os.environ['RUN_SECONDS']))
del x;torch.cuda.empty_cache();torch.cuda.synchronize()
print(json.dumps({'event':'completed'}),flush=True)
'''
