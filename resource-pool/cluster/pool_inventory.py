"""Read-only advertised GPU inventory; never an eligibility/free-capacity API.

Native quantities are extended-resource slots, not physical GPUs or free slots.
ResourceSlice capacities are advertised per device, not measured/free memory.
No sum across allocation paths, no synthesized device identity or tenant owner.
"""
import time


UNKNOWN = '미확인'


def _attribute(device, name):
    attrs = device.get('attributes', {})
    return attrs.get(name, attrs.get('gpu.nvidia.com/' + name, {})).get('string', '')


def _base(node):
    ready = next((c.get('status') for c in node.get('status', {}).get('conditions', [])
                  if c.get('type') == 'Ready'), None)
    return {'node': node['metadata']['name'],
            'model': node['metadata'].get('labels', {}).get('nvidia.com/gpu.product', UNKNOWN),
            'node_state': 'Ready' if ready == 'True' else 'NotReady' if ready == 'False' else UNKNOWN,
            'cordoned': '예' if node.get('spec', {}).get('unschedulable') else '아니오',
            'memory': UNKNOWN, 'uuid': UNKNOWN, 'occupancy': UNKNOWN,
             'deviceType': 'native', 'parentUuid': None, 'migProfile': None,
            'note': '광고량이며 빈 자원·작업 배치 가능 여부는 별도 확인'}


def project(nodes, slices):
    by_node = {}
    rows = []
    native_nodes = set()
    for node in nodes:
        name = node.get('metadata', {}).get('name')
        if not name or name in by_node:
            raise ValueError('Missing or duplicate node identity')
        by_node[name] = node
        status = node.get('status', {})
        allocatable, capacity = status.get('allocatable', {}), status.get('capacity', {})
        for resource in sorted(set(allocatable) | set(capacity)):
            if resource != 'nvidia.com/gpu' and not resource.startswith('nvidia.com/mig-'):
                continue
            raw = allocatable.get(resource)
            if raw is not None and not str(raw).isdigit():
                raise ValueError('Invalid native resource quantity')
            if raw is not None and int(raw) == 0 and str(capacity.get(resource, '0')) == '0':
                continue
            if raw is None or int(raw) > 0:
                native_nodes.add(name)
            rows.append(dict(_base(node), route='native / Device Plugin', resource=resource,
                             advertised=str(int(raw)) + ' 슬롯' if raw is not None else UNKNOWN))

    pools = {}
    for item in slices:
        spec = item.get('spec', {})
        if spec.get('driver') != 'gpu.nvidia.com':
            continue
        pool = spec.get('pool', {})
        generation = pool.get('generation')
        if not pool.get('name') or type(generation) is not int or generation < 0:
            raise ValueError('Invalid DRA pool generation')
        pools.setdefault(pool['name'], []).append(item)

    devices = []
    seen_uuid = set()
    seen_identity = set()
    for pool_name, items in sorted(pools.items()):
        generation = max(item['spec']['pool']['generation'] for item in items)
        current = [item for item in items if item['spec']['pool']['generation'] == generation]
        names = [item.get('metadata', {}).get('name') for item in current]
        if not all(names) or len(set(names)) != len(names):
            raise ValueError('Duplicate ResourceSlice identity')
        if any(type(item['spec']['pool'].get('resourceSliceCount')) is not int or
               item['spec']['pool']['resourceSliceCount'] != len(current) for item in current):
            raise ValueError('Incomplete DRA pool generation')
        for item in current:
            spec = item['spec']
            node_name = spec.get('nodeName')
            if node_name not in by_node:
                raise ValueError('DRA device node is not observed; unsupported shared pool')
            if not isinstance(spec.get('devices'), list):
                raise ValueError('DRA device list is not observed')
            for device in spec['devices']:
                kind, uuid = _attribute(device, 'type'), _attribute(device, 'uuid')
                if kind not in ('gpu', 'mig') or not uuid or not device.get('name'):
                    raise ValueError('Missing or unsupported DRA device identity')
                if kind == 'mig' and not _attribute(device, 'parentUUID'):
                    raise ValueError('MIG parent identity is not observed')
                identity = (pool_name, device['name'])
                if uuid in seen_uuid or identity in seen_identity:
                    raise ValueError('Duplicate DRA device identity')
                seen_uuid.add(uuid); seen_identity.add(identity)
                devices.append((node_name, device, kind, uuid))

    parents = {_attribute(device, 'parentUUID') for _, device, kind, _ in devices if kind == 'mig'}
    dra_nodes = set()
    for node_name, device, kind, uuid in devices:
        if kind == 'gpu' and uuid in parents:
            continue
        dra_nodes.add(node_name)
        memory = device.get('capacity', {}).get('memory', {}).get('value')
        rows.append(dict(_base(by_node[node_name]), route='DRA / ' + kind.upper(),
                         resource=device['name'], uuid=uuid, advertised='1 장치',
                          deviceType=kind, parentUuid=_attribute(device, 'parentUUID') or None,
                          migProfile=(_attribute(device, 'profile') or None) if kind == 'mig' else None,
                         model=_attribute(device, 'productName') or _base(by_node[node_name])['model'],
                         memory=str(memory) if memory is not None else UNKNOWN))
    for row in rows:
        if row['node'] in native_nodes & dra_nodes:
            row['note'] = 'native/DRA 중복 가능 · 장치 대응 확인 전 합산 금지'
    return sorted(rows, key=lambda row: (row['node'], row['route'], row['resource']))


def collect_vector(kube):
    nodes = kube.list_snapshot('nodes')
    slices = kube.list_snapshot('resourceslices')
    rows = project(nodes['items'], slices['items'])
    now = time.time()
    result = [{'metric': dict({key: UNKNOWN if value is None else value for key, value in row.items()},
                              __name__='gpu_ui_pool_inventory'), 'value': [now, '1']} for row in rows]
    if not result:
        result = [{'metric': {'__name__': 'gpu_ui_pool_inventory', 'node': '관측 장치 없음',
                              'note': '조회 성공 · 지원하는 GPU 광고 자원 없음'}, 'value': [now, '0']}]
    return {'status': 'success', 'data': {'resultType': 'vector', 'result': result}}
