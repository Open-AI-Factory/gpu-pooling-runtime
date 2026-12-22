"""Read-only projection of same-Pod DRA preallocation holds, not an allocator.

Reserved already consumes one Kubernetes allocation. API release never proves
driver release. Source lists/rows must come from the caller's complete current
collection; this projection is not an atomic snapshot or admission decision.
"""
import datetime as dt
import re
from reservation_contract import IMAGE, GATE, cuda_for_probe, template_for_kind, validate_mig_claim
from reservation_contract import validate_compute_claim, compute_capacity_ok

PREFIX = 'gpu.platform.io/'
NAMESPACE = 'ai-workflows'


def _time(value):
    if not isinstance(value, str) or not re.fullmatch(
            r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)', value):
        raise ValueError('Invalid RFC3339 timestamp')
    return dt.datetime.fromisoformat(value.replace('Z', '+00:00'))


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _state(pod, key, name):
    states = [x for x in pod.get('status', {}).get(key, []) if x.get('name') == name]
    _require(len(states) <= 1, 'Duplicate container status')
    return states[0].get('state', {}) if states else {}


def validate_execution_contract(pod, expires, kind):
    """Labels alone cannot establish that the bounded gate/CUDA code ran."""
    spec = pod['spec']
    cuda = cuda_for_probe(kind, pod['metadata'].get('annotations', {}).get(PREFIX + 'reservation-probe'))
    _require(spec.get('schedulerName') == 'kai-scheduler' and
             pod['metadata'].get('labels', {}).get('kai.scheduler/queue') == 'ai-factory-training' and
             spec.get('restartPolicy') == 'Never' and spec.get('preemptionPolicy') == 'Never' and
             spec.get('runtimeClassName') == 'nvidia' and spec.get('automountServiceAccountToken') is False,
             'Unexpected scheduler, queue, runtime or Pod lifecycle contract')
    _require(spec.get('resourceClaims') == [{'name': 'gpu', 'resourceClaimTemplateName': template_for_kind(kind)}],
             'Unexpected Claim template contract')
    _require([c.get('name') for c in spec.get('initContainers', [])] == ['reservation-gate'] and
             [c.get('name') for c in spec.get('containers', [])] == ['cuda'],
             'Unexpected execution gate/container contract')
    gate, main = spec['initContainers'][0], spec['containers'][0]
    _require(not gate.get('restartPolicy') and not main.get('restartPolicy'),
             'Restartable containers may bypass the one-shot execution gate')
    _require(not gate.get('resources', {}).get('claims') and
             main.get('resources', {}).get('claims') == [{'name': 'gpu'}],
             'Unexpected container Claim attachment')
    envs = []
    for container, code, names in [(gate, GATE, {'POD_UID','EXPIRES_AT','RESERVATION_TTL','NVIDIA_VISIBLE_DEVICES'}),
                                   (main, cuda, {'POD_UID','NODE_NAME','RUN_SECONDS','NVIDIA_VISIBLE_DEVICES'})]:
        _require(container.get('image') == IMAGE and container.get('command') == ['python','-u','-c',code] and
                 not container.get('args') and not container.get('envFrom'), 'Unexpected executable image/command')
        entries = container.get('env', [])
        env = {e['name']: e for e in entries}
        _require(len(entries) == len(env) and set(env) == names, 'Unexpected or duplicate execution environment')
        def field(name, path):
            item = env[name]; value = item.get('valueFrom', {}); ref = value.get('fieldRef', {})
            return (set(item) == {'name','valueFrom'} and set(value) == {'fieldRef'} and
                    set(ref) <= {'fieldPath','apiVersion'} and ref.get('fieldPath') == path and
                    ref.get('apiVersion', 'v1') == 'v1')
        _require(field('POD_UID', 'metadata.uid') and
                 ('NODE_NAME' not in env or field('NODE_NAME', 'spec.nodeName')),
                 'Execution identity must come from Pod downward fields')
        for name in names - {'POD_UID','NODE_NAME'}:
            _require(set(env[name]) == {'name','value'} and isinstance(env[name]['value'], str),
                     'Execution configuration must be explicit literal values')
        _require(env['NVIDIA_VISIBLE_DEVICES']['value'] == 'void', 'Unexpected device visibility fallback')
        envs.append(env)
    gate_env, main_env = envs
    _require(gate_env['EXPIRES_AT']['value'] == expires, 'Gate expiry differs from reservation metadata')
    def bounded(item, minimum, maximum):
        value = item['value']
        _require(bool(re.fullmatch(r'[1-9][0-9]*', value)) and minimum <= int(value) <= maximum,
                 'Execution duration exceeds protocol bounds')
        return int(value)
    ttl = bounded(gate_env['RESERVATION_TTL'], 60, 180)
    seconds = bounded(main_env['RUN_SECONDS'], 10, 60)
    _require(type(spec.get('activeDeadlineSeconds')) is int and spec['activeDeadlineSeconds'] == ttl + seconds + 60,
             'Pod deadline differs from bounded execution contract')
    mounts = gate.get('volumeMounts', [])
    volumes = spec.get('volumes', [])
    _require(len(mounts) == 1 and mounts[0].get('name') == 'control' and
             mounts[0].get('mountPath') == '/pool-control' and not mounts[0].get('readOnly') and
             not mounts[0].get('subPath') and not mounts[0].get('subPathExpr') and
             len(volumes) == 1 and volumes[0].get('name') == 'control' and
             set(volumes[0]) == {'name','emptyDir'} and volumes[0]['emptyDir'].get('sizeLimit') == '1Mi' and
             not main.get('volumeMounts'), 'Unexpected execution control volume')


def _allocation(snapshot, rows, pod, claim, record, terminal):
    """Prove one owned exclusive allocation in the current pool row."""
    requested_kind = record['requestKind']
    kind = requested_kind
    if kind == 'mig':
        validate_mig_claim(claim.get('spec'))
    if kind == 'compute':
        validate_compute_claim(claim.get('spec'))
    allocation = claim.get('status', {}).get('allocation')
    if allocation is None:
        record['apiAllocation'] = 'Unallocated'
        return False
    results = allocation.get('devices', {}).get('results', [])
    _require(len(results) == 1, 'Expected one allocated device')
    result = results[0]
    _require(result.get('driver') == 'gpu.nvidia.com' and result.get('request') == 'gpu',
             'Unexpected allocation driver/request')
    _require(not result.get('shareID') and not result.get('adminAccess') and
             not result.get('consumedCapacity') and
             (kind not in ('mig','compute') or not allocation.get('devices', {}).get('config')),
             'Shared or administrative allocation is unsupported')
    generations = [s['spec']['pool']['generation'] for s in snapshot['slices']
                   if s.get('spec', {}).get('driver') == result['driver'] and
                   s.get('spec', {}).get('pool', {}).get('name') == result.get('pool')]
    _require(bool(generations), 'Allocation pool is absent')
    devices = [(s['spec'], d) for s in snapshot['slices']
               if s.get('spec', {}).get('driver') == result['driver'] and
               s.get('spec', {}).get('pool', {}).get('name') == result.get('pool') and
               s['spec']['pool']['generation'] == max(generations)
               for d in s['spec'].get('devices', []) if d.get('name') == result.get('device')]
    _require(len(devices) == 1, 'Allocation device identity is ambiguous')
    spec, device = devices[0]
    attrs = device.get('attributes', {})
    def attr(name):
        return attrs.get(name, attrs.get('gpu.nvidia.com/' + name, {})).get('string')
    if requested_kind == 'compute':
        kind = attr('type')
        _require(kind in ('gpu','mig') and compute_capacity_ok(device),
                 'Compute allocation is not one GPU/MIG with at least 8GiB capacity')
        _require(kind != 'gpu' or str(attr('uuid')).startswith('GPU-'), 'Whole GPU identity is not observed')
    _require(spec.get('nodeName') == record['node'] and attr('type') == kind and
             bool(attr('uuid')) and not device.get('allowMultipleAllocations'),
             'Allocation is not the requested exclusive device type on the bound node')
    parent = attr('parentUUID') if kind == 'mig' else None
    profile = (attr('profile') or None) if kind == 'mig' else None
    _require(kind != 'mig' or (isinstance(parent, str) and bool(parent.strip()) and parent != attr('uuid')),
             'MIG parent identity is not observed')
    owner = NAMESPACE + '/' + claim['metadata']['name']
    matching = [r for r in rows if r.get('path') == 'DRA' and r.get('node') == record['node'] and
                r.get('resource') == result['device'] and r.get('uuid') == attr('uuid') and
                r.get('owner') == [owner] and r.get('assigned') == 1 and r.get('units') == 1 and
                (requested_kind != 'compute' or (r.get('deviceType') == kind and
                    r.get('capacity') == str(device.get('capacity', {}).get('memory', {}).get('value')))) and
                (kind != 'mig' or (r.get('deviceType') == kind and r.get('parentUuid') == parent and
                                  r.get('migProfile') == profile))]
    _require(len(matching) == 1, 'Pool row does not prove this allocation')
    consumers = claim.get('status', {}).get('reservedFor', [])
    expected = [{'resource': 'pods', 'name': pod['metadata']['name'], 'uid': pod['metadata']['uid']}]
    valid = (len(consumers) == 1 and all(consumers[0].get(k) == v for k, v in expected[0].items()) and
             consumers[0].get('apiGroup', '') == '')
    _require(valid or (terminal and not consumers), 'Claim consumer identity differs')
    record.update(uuid=attr('uuid'), deviceType=kind, parentUuid=parent, migProfile=profile,
                  capacity=matching[0].get('capacity'), apiAllocation='Allocated')
    return True


def _project(snapshot, rows, pod):
    meta = pod['metadata']; annotations = meta.get('annotations', {})
    requested_kind = annotations.get(PREFIX + 'reservation-kind', 'gpu')
    record = dict(name=meta.get('name'), namespace=meta.get('namespace'), podUid=meta.get('uid'),
        node=pod.get('spec', {}).get('nodeName'), phase='Unknown', reason='',
        expiresAt=annotations.get(PREFIX + 'reservation-expires-at'), claimName=None, claimUid=None,
        uuid=None, capacity=None, apiAllocation='Unknown', driverRelease='NotVerified',
        requestKind=requested_kind, deviceType=None if requested_kind == 'compute' else requested_kind,
        parentUuid=None, migProfile=None)
    try:
        _require(meta.get('namespace') == NAMESPACE and bool(meta.get('uid')) and bool(meta.get('name')),
                 'Unexpected namespace or missing Pod identity')
        _require(not meta.get('deletionTimestamp'), 'Pod deletion is in progress')
        _require(annotations.get(PREFIX + 'reservation-id') == meta['name'] and
                 annotations.get(PREFIX + 'pool-uid') == snapshot['pool']['metadata']['uid'],
                 'Reservation or pool identity differs')
        expires = _time(record['expiresAt']); observed = _time(snapshot['observedAt'])
        spec = pod['spec']
        validate_execution_contract(pod, record['expiresAt'], requested_kind)
        gate = _state(pod, 'initContainerStatuses', 'reservation-gate')
        main = _state(pod, 'containerStatuses', 'cuda')
        status = pod.get('status', {}); terminal = status.get('phase') in ('Succeeded', 'Failed')
        refs = status.get('resourceClaimStatuses', [])
        _require(len(refs) <= 1 and (not refs or refs[0].get('name') == 'gpu'), 'Ambiguous Pod Claim reference')
        name = refs[0].get('resourceClaimName') if refs else None
        owned = [c for c in snapshot['claims'] if c.get('metadata', {}).get('namespace') == NAMESPACE and
                 (c['metadata'].get('name') == name or any(o.get('uid') == meta['uid']
                  for o in c['metadata'].get('ownerReferences', [])))]
        _require(len(owned) <= 1, 'Multiple or conflicting Claim identities')
        allocated = False
        if owned:
            claim = owned[0]; cm = claim['metadata']
            record.update(claimName=cm.get('name'), claimUid=cm.get('uid'))
            _require(not cm.get('deletionTimestamp'), 'Claim deletion is in progress')
            owner = cm.get('ownerReferences', [])
            _require(bool(cm.get('uid')) and name == cm.get('name') and len(owner) == 1 and
                     all(owner[0].get(k) == v for k, v in dict(apiVersion='v1', kind='Pod',
                         name=meta['name'], uid=meta['uid'], controller=True).items()),
                     'Claim owner or Pod reference differs')
            allocated = _allocation(snapshot, rows, pod, claim, record, terminal)
        else:
            record['claimName'] = name
            record['apiAllocation'] = 'Unallocated'
        if record['node']:
            members = {n['name'] for n in snapshot['pool'].get('status', {}).get('nodes', [])}
            nodes = [n for n in snapshot['nodes'] if n['metadata']['name'] == record['node']]
            _require(record['node'] in members and len(nodes) == 1 and
                     [c.get('status') for c in nodes[0].get('status', {}).get('conditions', [])
                      if c.get('type') == 'Ready'] == ['True'] and
                     not nodes[0]['metadata'].get('deletionTimestamp'), 'Bound node is not a Ready pool member')
        if terminal:
            if allocated:
                record.update(phase='Releasing', reason='Terminal Pod still has an allocated Claim')
            elif gate.get('terminated', {}).get('exitCode') == 124 and not ('running' in main or 'terminated' in main):
                record.update(phase='Expired', reason='Gate expired; no API allocation remains')
            elif (status.get('phase') == 'Succeeded' and record['node'] and
                  gate.get('terminated', {}).get('exitCode') == 0 and
                  main.get('terminated', {}).get('exitCode') == 0 and main['terminated'].get('startedAt')):
                record.update(phase='Released', reason='CUDA completed; no API allocation remains')
            else:
                record.update(phase='Failed', reason='Pod terminated without successful CUDA completion')
        elif not allocated and not record['node'] and not ('running' in gate or 'running' in main or 'terminated' in main):
            record.update(phase='Pending', reason='KAI allocation/binding is not observed')
        else:
            _require(allocated and bool(record['node']), 'Active execution lacks a proven allocation/binding')
            if 'running' in gate and not ('running' in main or 'terminated' in main):
                _require(observed < expires, 'Reservation TTL elapsed; awaiting observed gate termination')
                record.update(phase='Reserved', reason='KAI allocated the GPU; execution gate is waiting')
            elif gate.get('terminated', {}).get('exitCode') == 0 and 'running' in main:
                record.update(phase='Running', reason='CUDA is running on the reserved Pod and Claim')
            else:
                raise ValueError('Execution transition is not yet proven')
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        record.update(phase='Unknown', reason=str(exc) if isinstance(exc, ValueError) else 'Malformed observation')
    return record


def project_reservations(snapshot, rows):
    pods = [p for p in snapshot['pods'] if p.get('metadata', {}).get('labels', {}).get(PREFIX + 'reservation') == 'hold-v1']
    _require(len(pods) <= 200, 'Reservation observation exceeds 200 records')
    identities = [(p['metadata'].get('namespace'), p['metadata'].get('name'), p['metadata'].get('uid')) for p in pods]
    _require(len(set(identities)) == len(identities), 'Duplicate reservation Pod identity')
    uids = [p['metadata'].get('uid') for p in pods if p['metadata'].get('uid')]
    _require(len(set(uids)) == len(uids), 'Duplicate reservation Pod UID')
    records = [_project(snapshot, rows, p) for p in sorted(pods,
               key=lambda p: (p['metadata'].get('namespace', ''), p['metadata'].get('name', '')))]
    summary = {key: sum(r['phase'].lower() == key for r in records)
               for key in ('reserved', 'running', 'releasing', 'unknown')}
    return {'reservations': records, 'reservationSummary': summary, 'reservationState': 'Observed'}
