#!/usr/bin/env python3
"""Read-only KRM console. API-unassigned is not an admission/reservation guarantee."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.parse
import urllib.request

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'gpu-execution-ui'))
import pool_inventory

KUBECONFIG = os.environ.get('KUBECONFIG', str(Path.home() / '.kube' / 'config'))


def request_count(pod, resource):
    def count(container):
        res = container.get('resources', {})
        raw = res.get('requests', {}).get(resource, res.get('limits', {}).get(resource, '0'))
        if not str(raw).isdigit():
            raise ValueError('Invalid native GPU request')
        return int(raw)
    spec = pod['spec']
    regular = sum(count(c) for c in spec.get('containers', []))
    sidecars = peak = 0
    for c in spec.get('initContainers', []):
        if c.get('restartPolicy') == 'Always':
            sidecars += count(c)
            peak = max(peak, sidecars)
        else:
            peak = max(peak, sidecars + count(c))
    effective = max(regular + sidecars, peak)
    if resource in spec.get('resources', {}).get('requests', {}):
        effective = max(effective, count({'resources': spec['resources']}))
    overhead = spec.get('overhead', {}).get(resource, '0')
    if not str(overhead).isdigit():
        raise ValueError('Invalid GPU overhead')
    return effective + int(overhead)


def measurement(snapshot, node, uuid, name):
    matches = []
    for series in snapshot.get('telemetry', []):
        m = series.get('metric', {})
        if m.get('__name__') != name or (m.get('node') or m.get('hostname')) != node:
            continue
        if uuid and m.get('UUID') != uuid:
            continue
        # Never attribute a parent measurement to a MIG or sum duplicate exporters.
        if m.get('GPU_I_ID') is not None or m.get('GPU_CI_ID') is not None:
            continue
        values = series.get('values', [])
        if not values:
            continue
        ts, raw = values[-1]
        age = snapshot['observedEpoch'] - float(ts)
        val = float(raw)
        if 0 <= age <= 60 and math.isfinite(val) and 0 <= val < 2 ** 40:
            matches.append(val / 1024)
    return matches[0] if len(matches) == 1 else None


def project(s):
    members = {n['name'] for n in s['pool'].get('status', {}).get('nodes', [])}
    nodes = {n['metadata']['name']: n for n in s['nodes']}
    if not members or not members <= set(nodes):
        raise ValueError('Pool membership empty or member Node missing; no free-resource inference')
    # Validate complete DRA generations before applying KRM membership filtering.
    inventory = [r for r in pool_inventory.project(s['nodes'], s['slices']) if r['node'] in members]
    latest = {}
    for sl in s['slices']:
        sp = sl['spec']
        if sp.get('driver') == 'gpu.nvidia.com':
            pool = sp['pool']; latest[pool['name']] = max(latest.get(pool['name'], -1), pool['generation'])
    identity = {}; shared = set(); parents = {}
    for sl in s['slices']:
        sp = sl['spec']; pool = sp.get('pool', {})
        if sp.get('driver') != 'gpu.nvidia.com' or pool.get('generation') != latest.get(pool.get('name')):
            continue
        for d in sp.get('devices', []):
            uuid = pool_inventory._attribute(d, 'uuid')
            identity[(sp['driver'], pool['name'], d['name'])] = uuid
            parent = pool_inventory._attribute(d, 'parentUUID')
            if parent:
                parents[uuid] = parent
            if d.get('allowMultipleAllocations'):
                shared.add(uuid)
    allocated = {}
    unmatched = []
    for claim in s['claims']:
        m = claim['metadata']; name = m.get('namespace', '') + '/' + m['name']
        for result in claim.get('status', {}).get('allocation', {}).get('devices', {}).get('results', []):
            if result.get('driver') != 'gpu.nvidia.com':
                continue
            key = (result['driver'], result['pool'], result['device'])
            if key not in identity:
                unmatched.append(name)
            else:
                allocated.setdefault(identity[key], set()).add(name)
    if unmatched:
        raise ValueError('Allocated NVIDIA Claim not in current inventory; retry after reconciliation')
    active = [p for p in s['pods'] if p.get('status', {}).get('phase') not in ('Succeeded', 'Failed')]
    dra_nodes = {item['node'] for item in inventory if item['route'].startswith('DRA')}
    for p in active:
        spec = p['spec']
        if spec.get('nodeName') not in dra_nodes:
            continue
        resources = set(spec.get('overhead', {}))
        containers = spec.get('containers', []) + spec.get('initContainers', [])
        for c in containers + [{'resources': spec.get('resources', {})}]:
            res = c.get('resources', {})
            resources.update(set(res.get('requests', {})) | set(res.get('limits', {})))
        if any(request_count(p, r) > 0 for r in resources
               if r == 'nvidia.com/gpu' or r.startswith('nvidia.com/mig-')):
            raise ValueError('Active native requests overlap DRA despite withdrawn supply')
    rows = []
    for item in inventory:
        node = nodes[item['node']]; labels = node['metadata'].get('labels', {})
        native = item['route'].startswith('native')
        uuid = None if native else item['uuid']
        units = int(item['advertised'].split()[0]) if item['advertised'] != pool_inventory.UNKNOWN else None
        if native and units == 0:
            requested = sum(request_count(p, item['resource']) for p in active
                            if p['spec'].get('nodeName') == item['node'])
            if not requested:
                continue
        native_whole = (native and item['resource'] == 'nvidia.com/gpu' and units == 1
                        and labels.get('nvidia.com/gpu.count') == '1'
                        and (labels.get('nvidia.com/mig.capable') == 'false'
                             or labels.get('nvidia.com/mig.strategy', 'none') == 'none')
                        and 'MIG' not in item['model'])
        assigned = None; owner = []; reason = ''
        if '중복' in item['note']:
            raise ValueError('Native/DRA overlap: device identity must be reconciled before totals')
        if native:
            mode = labels.get('nvidia.com/gpu.sharing-strategy')
            replicas = labels.get('nvidia.com/gpu.replicas')
            if mode != 'none' or replicas != '1':
                reason = 'sharing/unverified native mode'
            elif units is not None:
                assigned = 0
                for p in active:
                    if p['spec'].get('nodeName') != item['node']:
                        continue
                    amount = request_count(p, item['resource'])
                    if amount:
                        assigned += amount
                        owner.append(p['metadata']['namespace'] + '/' + p['metadata']['name'])
                if assigned > units:
                    assigned = None; reason = 'requests exceed advertised slots'
            capacity = labels.get('nvidia.com/gpu.memory', '?') + 'Mi' if native_whole else '?'
        else:
            owner = sorted(allocated.get(uuid, set()))
            if parents.get(uuid) in allocated:
                reason = 'parent GPU has a Claim allocation'
            elif uuid in shared or len(owner) > 1:
                reason = 'shared device accounting unsupported'
            else:
                assigned = int(bool(owner))
            capacity = item['memory']
        telemetry_ok = native_whole or (not native and item['route'] == 'DRA / GPU')
        used = measurement(s, item['node'], uuid, 'DCGM_FI_DEV_FB_USED') if telemetry_ok else None
        free = measurement(s, item['node'], uuid, 'DCGM_FI_DEV_FB_FREE') if telemetry_ok else None
        flags = []
        if item['node_state'] != 'Ready': flags.append(item['node_state'])
        if node.get('spec', {}).get('unschedulable'): flags.append('cordoned')
        if node.get('spec', {}).get('taints'): flags.append('tainted')
        rows.append({'node': item['node'], 'model': item['model'].replace('NVIDIA ', '').replace('NVIDIA-', ''),
                     'path': 'native' if native else 'DRA', 'resource': item['resource'], 'uuid': uuid,
                     'deviceType': item['deviceType'], 'parentUuid': item['parentUuid'],
                     'migProfile': item['migProfile'],
                     'capacity': capacity, 'units': units, 'assigned': assigned,
                     'unassigned': units - assigned if assigned is not None and units is not None else None,
                     'usedGiB': used, 'freeGiB': free, 'owner': owner, 'note': reason,
                     'nodeFlags': flags})
    if any(r['units'] is None for r in rows):
        raise ValueError('Advertised slot quantity missing')
    summary = {'units': sum(r['units'] for r in rows),
               'assigned': sum(r['assigned'] or 0 for r in rows),
               'unassigned': sum(r['unassigned'] or 0 for r in rows),
               'unknown': sum(r['units'] for r in rows if r['assigned'] is None)}
    return {'pool': s['pool']['metadata']['name'], 'poolUid': s['pool']['metadata']['uid'],
            'nodeCount': len(members), 'gpuNodeCount': len({r['node'] for r in rows}),
            'observedAt': s['observedAt'], 'collectionStartedAt': s.get('collectionStartedAt'),
            'sourceVersions': s.get('sourceVersions', {}), 'summary': summary, 'rows': rows,
            'warnings': s.get('warnings', [])}


def collect(pool, kubeconfig):
    def get(resource, name=None, namespace=None):
        args = ['kubectl', '--kubeconfig=' + kubeconfig, '--request-timeout=15s', 'get', resource]
        if name: args.append(name)
        if namespace: args += ['-n', namespace]
        elif resource in ('pods', 'resourceclaims'): args += ['-A']
        proc = subprocess.run(args + ['-o', 'json'], text=True, capture_output=True, timeout=20, check=True)
        obj = json.loads(proc.stdout)
        if obj.get('metadata', {}).get('continue'):
            raise ValueError('Incomplete Kubernetes list')
        return obj
    start = datetime.datetime.now(datetime.timezone.utc).isoformat()
    obj = get('nodepools.kai.resources', pool)
    raw = {key: get(res) for key, res in [('nodes', 'nodes'), ('pods', 'pods'),
           ('claims', 'resourceclaims'), ('slices', 'resourceslices')]}
    s = {key: val['items'] for key, val in raw.items()}
    s.update(pool=obj, collectionStartedAt=start, telemetry=[], warnings=[],
             sourceVersions={key: val.get('metadata', {}).get('resourceVersion') for key, val in raw.items()})
    s['sourceVersions']['nodepool'] = obj['metadata']['resourceVersion']
    try:
        svc = get('svc', 'ai-monitoring-prometheus', 'monitoring')
        base = 'http://' + svc['spec']['clusterIP'] + ':9090'
        query = '{__name__=~"DCGM_FI_DEV_FB_(USED|FREE)"}[1m]'
        with urllib.request.urlopen(base + '/api/v1/query?' + urllib.parse.urlencode({'query': query}), timeout=8) as response:
            metrics = json.load(response)
        if metrics.get('status') != 'success' or metrics.get('data', {}).get('resultType') != 'matrix':
            raise ValueError('Unexpected Prometheus response')
        s['telemetry'] = metrics['data']['result']
    except Exception as exc:
        s['warnings'].append('GPU telemetry unavailable: ' + type(exc).__name__)
    again = get('nodepools.kai.resources', pool)
    if again['metadata']['uid'] != obj['metadata']['uid'] or again.get('status', {}).get('nodes') != obj.get('status', {}).get('nodes'):
        raise ValueError('Pool membership changed during collection; query again')
    s['observedEpoch'] = time.time()
    s['observedAt'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    return s


def table(headers, rows):
    strings = [[str(v) for v in row] for row in [headers] + rows]
    widths = [max(len(row[i]) for row in strings) for i in range(len(headers))]
    return '\n'.join('  '.join(v.ljust(widths[i]) for i, v in enumerate(row)) for row in strings)


def row_state(row, reservations=None):
    """Show API accounting; only a matching observed hold can refine Allocated."""
    assigned = row['assigned']
    if assigned is None:
        return 'Unknown'
    if assigned == 0:
        return 'Free(API)'
    if row['path'] == 'DRA' and row.get('uuid') and assigned == row['units'] == 1:
        matches = [record for record in reservations or [] if record.get('uuid') == row['uuid']]
        if len(matches) == 1:
            record = matches[0]
            owner = (record.get('namespace') or '') + '/' + (record.get('claimName') or '')
            if (record.get('node') == row['node'] and row['owner'] == [owner] and
                    record.get('apiAllocation') == 'Allocated' and
                    record.get('phase') in ('Reserved', 'Running', 'Releasing')):
                return record['phase']
    return 'Allocated' if assigned == row['units'] else 'Mixed'


def render(result, reservations=None):
    def known(v):
        return v is not None and v not in ('', '?', pool_inventory.UNKNOWN)
    def display(v):
        return 'Unknown' if not known(v) else ('%.2f' % v if isinstance(v, float) else v)
    s = result['summary']
    lines = ['Observed: ' + result['observedAt'], table(
        ['POOL', 'NODES', 'GPU_NODES', 'UNITS', 'ASSIGNED', 'UNASSIGNED', 'UNKNOWN'],
        [[result['pool'], result['nodeCount'], result['gpuNodeCount'], s['units'], s['assigned'], s['unassigned'], s['unknown']]]), '',
        table(['NODE', 'TYPE', 'PARTITION', 'MEM', 'UNITS', 'API_A/U', 'STATE', 'OWNER'],
              [[r['node'], {'gpu': 'GPU', 'mig': 'MIG', 'native': 'native'}.get(r.get('deviceType'), 'Unknown'),
                r['resource'], display(r['capacity']), r['units'],
                str(display(r['assigned'])) + '/' + str(display(r['unassigned'])), row_state(r, reservations),
                ','.join(r['owner']) or '-'] for r in result['rows']]), '']
    vram_counts = []
    for r in result['rows']:
        lines.append(r['node'] + ' | ' + r['resource'] + ' | ' + r['model'] + ' | ' + r['path'])
        details = [label + ': ' + str(display(r.get(key))) for label, key in
                   [('UUID', 'uuid'), ('Parent', 'parentUuid'), ('Profile', 'migProfile')] if known(r.get(key))]
        vram = [(label, r[key]) for label, key in [('used', 'usedGiB'), ('free', 'freeGiB')] if known(r[key])]
        vram_counts.append(len(vram))
        if vram:
            details.append('VRAM ' + '/'.join(label for label, value in vram) + ' GiB: ' +
                           '/'.join(str(display(value)) for label, value in vram))
        if details:
            lines.append('  ' + ' | '.join(details))
        if r['nodeFlags'] or r['note']:
            lines.append('  ' + '; '.join(r['nodeFlags'] + ([r['note']] if r['note'] else [])))
    vram_status = ('VRAM: no current measurements (not collected or stale).' if not any(vram_counts) else
                   'VRAM: unavailable values omitted (not collected or stale).' if any(n < 2 for n in vram_counts) else
                   'VRAM: current measurements shown.')
    lines += ['', 'UNITS: advertised native slots / DRA devices; no cross-provider double count.',
              'API_A/U = ASSIGNED/UNASSIGNED. Free(API) means API-unassigned, not driver release or placement guarantee.',
              'Native rows aggregate resource slots, not individual partition identities. MEM is advertised device capacity.',
              'NUMA/NVLINK/NIC: not collected. Unknown means unverified, not zero or absent.',
              vram_status + ' Measured VRAM is not a reservable memory budget.',
              ('Separate reservation state: not collected.' if reservations is None else
               'Reserved/Running/Releasing are verified reservation phases within Assigned, not additional units.'),
              'Reads are not an atomic reservation snapshot.']
    lines += ['Warning: ' + w for w in result['warnings']]
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pool', nargs='?', default='default')
    parser.add_argument('--kubeconfig', default=KUBECONFIG)
    parser.add_argument('--json', action='store_true', help='full read-only observation and source versions')
    args = parser.parse_args()
    try:
        result = project(collect(args.pool, args.kubeconfig))
        print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else render(result))
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print('Observation failed (no FREE inference): ' + str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
