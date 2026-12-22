"""Read-only, fail-closed GPU VRAM accounting from raw Kubernetes objects.

No metric, request minimum, host RAM limit, or MPS client cap is allocation.
This module is deliberately independent of Grafana and scheduling mutations.
"""
from copy import deepcopy
from decimal import Decimal, InvalidOperation
import hashlib
import json
import re

GPU_DRIVER = 'gpu.nvidia.com'
GIB = 1024 ** 3


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False).encode('utf-8')).hexdigest()


def quantity_bytes(raw):
    """Exact positive integer-byte subset of Kubernetes Quantity; reject unknown.

    Supports binary/decimal suffixes and decimal exponent notation. Fractional
    bytes and CPU-style milli quantities are rejected instead of rounded.
    """
    match = re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)(Ki|Mi|Gi|Ti|Pi|Ei|k|K|M|G|T|P|E|[eE][+-]?[0-9]+|)', str(raw))
    if not match:
        raise ValueError('invalid GPU memory capacity')
    suffix = match[2]
    binary = {'Ki': 1, 'Mi': 2, 'Gi': 3, 'Ti': 4, 'Pi': 5, 'Ei': 6}
    decimal = {'k': 1, 'K': 1, 'M': 2, 'G': 3, 'T': 4, 'P': 5, 'E': 6}
    try:
        if suffix in binary:
            scale = Decimal(1024) ** binary[suffix]
        elif suffix in decimal:
            scale = Decimal(1000) ** decimal[suffix]
        elif suffix:
            exponent = int(suffix[1:])
            if abs(exponent) > 20:
                raise ValueError('capacity exponent out of bounds')
            scale = Decimal(10) ** exponent
        else:
            scale = Decimal(1)
        value = Decimal(match[1]) * scale
        if value <= 0 or value != value.to_integral_value() or value > 2 ** 63 - 1:
            raise ValueError('capacity must be positive integer bytes within int64')
        return int(value)
    except InvalidOperation as exc:
        raise ValueError('invalid GPU memory capacity') from exc


def _items(snapshot, key, alias=None):
    raw = snapshot.get(key, snapshot.get(alias) if alias else None)
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and isinstance(raw.get('items'), list):
        if raw.get('metadata', {}).get('continue'):
            raise ValueError('incomplete paginated list: ' + key)
        return raw['items']
    raise ValueError('missing complete list: ' + key)


def _attr(device, key, driver=GPU_DRIVER):
    attrs = device.get('attributes', {})
    value = attrs.get(key, attrs.get(driver + '/' + key, {}))
    return value.get('string') if isinstance(value, dict) else None


def inventory_from_slices(slices):
    """Latest complete pool generation, exact capacities and device incarnations.

    All slices in a pool generation must be present. Mixed generations are
    accepted only when the latest generation is complete; stale slices ignored.
    """
    groups, devices, uuids, warnings = {}, {}, {}, []
    for resource in slices:
        spec = resource.get('spec', {})
        if spec.get('driver') != GPU_DRIVER:
            continue
        pool = spec.get('pool', {})
        if not resource.get('metadata', {}).get('uid') or not pool.get('name'):
            raise ValueError('ResourceSlice identity missing')
        generation = pool.get('generation')
        if type(generation) is not int or generation < 0:
            raise ValueError('invalid pool generation')
        groups.setdefault((spec['driver'], pool['name']), []).append(resource)
    for (driver, pool), group in sorted(groups.items()):
        latest = max(r['spec']['pool']['generation'] for r in group)
        current = [r for r in group if r['spec']['pool']['generation'] == latest]
        counts = {r['spec']['pool'].get('resourceSliceCount') for r in current}
        if counts != {len(current)} or len({r['metadata']['uid'] for r in current}) != len(current):
            raise ValueError('incomplete or duplicate ResourceSlice pool: ' + pool)
        nodes = {r['spec'].get('nodeName') for r in current}
        if len(nodes) != 1 or not next(iter(nodes)):
            raise ValueError('unsupported non-node-local or inconsistent pool: ' + pool)
        for resource in current:
            spec = resource['spec']
            for device in spec.get('devices', []):
                # v1 fields are direct. Older BasicDevice is handled explicitly.
                body = device.get('basic', device)
                kind = _attr(body, 'type', driver)
                if kind not in ('gpu', 'mig'):
                    raise ValueError('unknown NVIDIA device type')
                uuid, name = _attr(body, 'uuid', driver), device.get('name')
                parent = _attr(body, 'parentUUID', driver)
                if not name or not uuid or (kind == 'mig' and not parent):
                    raise ValueError('GPU/MIG identity missing')
                key = (driver, pool, name)
                if key in devices or uuid in uuids:
                    raise ValueError('duplicate device identity or UUID')
                raw_capacity = body.get('capacity', {}).get('memory', {}).get('value')
                capacity = quantity_bytes(raw_capacity)
                if body.get('allowMultipleAllocations') or device.get('allowMultipleAllocations'):
                    raise ValueError('consumable-capacity accounting not supported by exclusive ledger')
                value = {'driver': driver, 'pool': pool, 'device': name,
                         'uuid': uuid, 'parentUuid': parent, 'node': spec['nodeName'],
                         'kind': kind, 'profile': _attr(body, 'profile', driver),
                         'capacityBytes': capacity, 'capacityRaw': raw_capacity,
                         'poolGeneration': latest, 'sliceUid': resource['metadata']['uid'],
                         'sliceResourceVersion': resource['metadata'].get('resourceVersion'),
                         'includedInPoolCapacity': True}
                devices[key], uuids[uuid] = value, key
    # A physical parent can be present as inventory metadata, but isn't an
    # additional allocatable pool alongside its MIG children.
    parents = {v['parentUuid'] for v in devices.values() if v['kind'] == 'mig'}
    for value in devices.values():
        if value['kind'] == 'gpu' and value['uuid'] in parents:
            value['includedInPoolCapacity'] = False
            warnings.append('physical-parent-excluded:' + value['uuid'])
    return devices, warnings


def _sharing_mode(claim, device_key):
    allocation = claim.get('status', {}).get('allocation', {}).get('devices', {})
    requests = {r.get('request', '') for r in allocation.get('results', [])
                if (r.get('driver'), r.get('pool'), r.get('device')) == device_key}
    def applicable(config):
        return (config.get('opaque', {}).get('driver') == device_key[0]
                and (not config.get('requests') or any(
                    r == q or r.startswith(q + '/') for r in requests for q in config['requests'])))
    configs = [c for c in allocation.get('config', []) if applicable(c)]
    if not configs:
        configs = [c for c in claim.get('spec', {}).get('devices', {}).get('config', []) if applicable(c)]
    modes = []
    for config in configs:
        params = config['opaque'].get('parameters', {})
        if (not isinstance(params, dict) or params.get('apiVersion') != 'resource.nvidia.com/v1beta1'
                or params.get('kind') not in ('GpuConfig', 'MigDeviceConfig')):
            raise ValueError('unsupported device config')
        sharing = params.get('sharing')
        if sharing is None:
            modes.append('exclusive')
        elif isinstance(sharing, dict) and sharing.get('strategy') == 'MPS':
            modes.append('mps-shared-claim')
        else:
            raise ValueError('unknown sharing strategy')
    if len(set(modes)) > 1:
        raise ValueError('conflicting sharing config')
    return modes[0] if modes else 'exclusive'


def _policy_limit(policy, tenant):
    spec = policy.get('spec', {})
    ref = spec.get('tenantRef', {})
    if ref.get('name') != tenant['tenantName'] or ref.get('uid') != tenant['tenantUid']:
        raise ValueError('policy tenant UID mismatch')
    limit = spec.get('gpuMemoryLimitBytes')
    if type(limit) is not int or not 0 <= limit <= 2 ** 63 - 1:
        raise ValueError('GPU memory limit must be integer bytes')
    mode = spec.get('mode', 'Observe')
    if mode not in ('Observe', 'Enforce'):
        raise ValueError('unknown budget mode')
    return limit, mode


def account_snapshot(snapshot, policies=None):
    """Return tenant costs from allocated claims, with evidence and no mutations.

    ``allocatedBytes=None`` means untrusted, not zero. ``knownAllocatedBytes`` is
    a diagnostic lower bound only. Namespace labels alone never prove tenancy.
    List snapshots must be complete; callers must also bound observation age.
    This is accounting, not an approval or a snapshot-consistent API transaction.
    """
    errors, warnings, lists = [], [], {}
    for key, alias in [('tenants', None), ('namespaces', None), ('resourceSlices', 'slices'),
                       ('resourceClaims', 'claims'), ('pods', None)]:
        try:
            lists[key] = _items(snapshot, key, alias)
        except ValueError as exc:
            errors.append(str(exc)); lists[key] = []
    tenants, by_name = {}, {}
    for obj in lists['tenants']:
        meta = obj.get('metadata', {})
        name, uid = meta.get('name'), meta.get('uid')
        if not name or not uid or name in by_name or uid in tenants:
            errors.append('ambiguous or missing Tenant identity'); continue
        row = {'tenantName': name, 'tenantUid': uid, 'allocatedBytes': None,
               'knownAllocatedBytes': 0, 'evidence': [], 'errors': [], 'warnings': [],
               'gpuMemoryLimitBytes': None, 'remainingBudgetBytes': None,
               'overBudgetBytes': None, 'policyMode': None, 'policyConfigured': False}
        tenants[uid], by_name[name] = row, uid
    namespace_index = {}
    for obj in lists['namespaces']:
        meta = obj.get('metadata', {})
        name, uid = meta.get('name'), meta.get('uid')
        label = meta.get('labels', {}).get('capsule.clastix.io/tenant')
        owners = [r for r in meta.get('ownerReferences', []) if r.get('kind') == 'Tenant'
                  and r.get('apiVersion', '').startswith('capsule.clastix.io/')]
        tenant_uid = by_name.get(label)
        valid = bool(name and uid and tenant_uid and len(owners) == 1
                     and owners[0].get('uid') == tenant_uid and owners[0].get('name') == label)
        if name in namespace_index:
            errors.append('duplicate Namespace name'); continue
        namespace_index[name] = {'uid': uid, 'tenantUid': tenant_uid if valid else None}
        if tenant_uid and not valid:
            tenants[tenant_uid]['errors'].append('namespace-owner-UID-mismatch:' + str(name))
    try:
        inventory, inventory_warnings = inventory_from_slices(lists['resourceSlices'])
        warnings.extend(inventory_warnings)
    except (ValueError, TypeError, KeyError) as exc:
        inventory = {}; errors.append('inventory-untrusted:' + str(exc))
    pods = {}
    for pod in lists['pods']:
        meta = pod.get('metadata', {})
        uid = meta.get('uid')
        if not uid or uid in pods:
            errors.append('ambiguous or missing Pod UID'); continue
        pods[uid] = pod
    unowned, claim_uids, device_claims = [], set(), {}
    for claim in lists['resourceClaims']:
        meta, status = claim.get('metadata', {}), claim.get('status', {})
        claim_uid = meta.get('uid')
        if not claim_uid or claim_uid in claim_uids:
            errors.append('ambiguous or missing ResourceClaim UID'); continue
        claim_uids.add(claim_uid)
        results = status.get('allocation', {}).get('devices', {}).get('results', [])
        results = [r for r in results if r.get('driver') == GPU_DRIVER]
        if not results:
            continue
        namespace = namespace_index.get(meta.get('namespace'), {})
        tenant = tenants.get(namespace.get('tenantUid'))
        # Device ownership conflicts are cluster-wide, even when the other
        # Claim cannot be attributed to a verified Capsule tenant. Register
        # results before the unowned-claim branch or any per-claim error.
        for device_key in {(r.get('driver'), r.get('pool'), r.get('device')) for r in results}:
            device_claims.setdefault(device_key, []).append((tenant, claim_uid))
        if tenant is None:
            unowned.append({'claimUid': claim_uid, 'claimName': meta.get('name'),
                            'namespace': meta.get('namespace'), 'reason': 'unverified-tenant-membership'})
            continue
        consumers = []
        for ref in status.get('reservedFor', []):
            pod = pods.get(ref.get('uid'))
            pmeta = pod.get('metadata', {}) if pod else {}
            same = (ref.get('resource') == 'pods' and ref.get('apiGroup', '') == ''
                    and pmeta.get('name') == ref.get('name') and pmeta.get('namespace') == meta.get('namespace'))
            consumers.append({'podUid': ref.get('uid'), 'podName': ref.get('name'),
                              'identityVerified': bool(same),
                              'phase': pod.get('status', {}).get('phase') if same else None})
            if not same:
                tenant['warnings'].append('unverified-consumer-retains-charge:' + str(ref.get('uid')))
        seen = set()
        for result in results:
            key = (result.get('driver'), result.get('pool'), result.get('device'))
            if key in seen:
                continue
            seen.add(key)
            device = inventory.get(key)
            if not device:
                tenant['errors'].append('allocated-device-not-in-current-inventory:' + str(key)); continue
            if not device['includedInPoolCapacity']:
                tenant['errors'].append('allocated-physical-parent-has-MIG-children'); continue
            if result.get('adminAccess') or result.get('consumedCapacity') or result.get('shareID'):
                tenant['errors'].append('unsupported-admin-or-consumable-allocation'); continue
            try:
                mode = _sharing_mode(claim, key)
            except ValueError as exc:
                tenant['errors'].append(str(exc)); continue
            evidence = dict(deepcopy(device), claimUid=claim_uid, claimName=meta.get('name'),
                            claimResourceVersion=meta.get('resourceVersion'), namespace=meta.get('namespace'),
                            namespaceUid=namespace['uid'], tenantUid=tenant['tenantUid'], mode=mode,
                            consumers=consumers, chargeBasis='full-advertised-device-capacity',
                            clientCapsAreReservations=False)
            tenant['evidence'].append(evidence)
            tenant['knownAllocatedBytes'] += device['capacityBytes']
    for key, refs in device_claims.items():
        if len(refs) > 1:
            errors.append('device-allocated-to-multiple-claims:' + str(key))
            for tenant, _ in refs:
                if tenant is not None:
                    tenant['errors'].append('device-allocated-to-multiple-claims:' + str(key))
    if policies is None:
        policies = snapshot.get('budgets', [])
    if isinstance(policies, dict):
        policies = policies.get('items', [])
    policy_groups = {}
    for policy in policies:
        ref = policy.get('spec', {}).get('tenantRef', {})
        matched = by_name.get(ref.get('name'))
        if matched:
            policy_groups.setdefault(matched, []).append(policy)
    for uid, tenant in tenants.items():
        matches = policy_groups.get(uid, [])
        if len(matches) > 1:
            tenant['errors'].append('multiple-budget-policies')
        elif matches:
            try:
                limit, mode = _policy_limit(matches[0], tenant)
                tenant.update(gpuMemoryLimitBytes=limit, policyMode=mode, policyConfigured=True)
            except ValueError as exc:
                tenant['errors'].append(str(exc))
        if not errors and not tenant['errors']:
            tenant['allocatedBytes'] = tenant['knownAllocatedBytes']
            if tenant['gpuMemoryLimitBytes'] is not None:
                delta = tenant['gpuMemoryLimitBytes'] - tenant['allocatedBytes']
                tenant.update(remainingBudgetBytes=max(0, delta), overBudgetBytes=max(0, -delta))
    return {'schemaVersion': 'gpu-memory-accounting/v1alpha1',
            'complete': not errors and all(not t['errors'] for t in tenants.values()),
            'enforcementReady': False, 'tenants': sorted(tenants.values(), key=lambda t: t['tenantName']),
            'unownedClaims': unowned, 'errors': errors, 'warnings': warnings,
            'inventory': list(inventory.values()),
            'poolCapacityBytes': (sum(d['capacityBytes'] for d in inventory.values()
                                      if d['includedInPoolCapacity']) if not errors else None),
            'snapshotDigest': canonical_digest(snapshot),
            'basis': 'DRA advertised capacity, not host RAM or measured VRAM'}
