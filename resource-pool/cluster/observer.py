"""Read cluster inventory; write only one GpuResourcePool status subresource."""
import datetime as dt
import json
import math
import os
from pathlib import Path
import ssl
import sys
import time
import urllib.parse
import urllib.request

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'gpu-pool-cli'))
import pool_console
from reservation_status import project_reservations

OBJECT_PATH = '/apis/gpu.platform.io/v1alpha1/gpuresourcepools'
POOL_PATH = '/apis/kai.resources/v1alpha1/nodepools/'
MAX_SECONDS = 30


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat().replace('+00:00', 'Z')


class API:
    def __init__(self, base, ca, token, name, context=None):
        self.base = base
        self.context = context if context is not None else ssl.create_default_context(cafile=ca)
        self.token = Path(token)
        self.write_path = OBJECT_PATH + '/' + name + '/status'
        self.deadline = None

    def request(self, path, data=None):
        if not path.startswith('/') or path.startswith('//'):
            raise ValueError('Only local API paths permitted')
        if data is not None and path != self.write_path:
            raise ValueError('Only target status writes permitted')
        timeout = 8 if self.deadline is None else min(8, self.deadline - time.monotonic())
        if timeout <= 0:
            raise TimeoutError('Collection deadline exceeded')
        headers = {'Authorization': 'Bearer ' + self.token.read_text().strip(), 'Accept': 'application/json'}
        if data is not None:
            headers['Content-Type'] = 'application/json-patch+json'
        request = urllib.request.Request(self.base + path, headers=headers,
            data=None if data is None else json.dumps(data, allow_nan=False).encode(),
            method='GET' if data is None else 'PATCH')
        with urllib.request.urlopen(request, context=self.context, timeout=timeout) as response:
            raw = response.read(10 * 1024 * 1024 + 1)
        if len(raw) > 10 * 1024 * 1024:
            raise ValueError('API response exceeds size limit')
        return json.loads(raw)


def list_all(api, path):
    rows, token, seen, version = [], '', set(), None
    for _ in range(100):
        result = api.request(path + '?' + urllib.parse.urlencode({'limit':500, 'continue':token}))
        meta = result['metadata']
        rv = meta.get('resourceVersion')
        if not rv or (version is not None and rv != version):
            raise ValueError('Incomplete or inconsistent list version')
        version = rv
        rows.extend(result['items'])
        token = meta.get('continue', '')
        if not token:
            return {'metadata': {'resourceVersion': version}, 'items': rows}
        if token in seen:
            raise ValueError('Pagination cursor repeated')
        seen.add(token)
    raise ValueError('Pagination limit exceeded')


def telemetry(base, deadline=None):
    query = '{__name__=~"DCGM_FI_DEV_FB_(USED|FREE)"}[1m]'
    url = base.rstrip('/') + '/api/v1/query?' + urllib.parse.urlencode({'query':query})
    remaining=5 if deadline is None else min(5,deadline-time.monotonic())
    if remaining<=0:raise TimeoutError('Collection deadline exceeded')
    with urllib.request.urlopen(url, timeout=remaining) as response:
        raw = response.read(2 * 1024 * 1024 + 1)
    if len(raw) > 2 * 1024 * 1024:
        raise ValueError('Telemetry response exceeds size limit')
    value = json.loads(raw)
    if value.get('status') != 'success' or value.get('data',{}).get('resultType') != 'matrix':
        raise ValueError('Invalid telemetry response')
    return value['data']['result']


def collect(api, ref, prometheus):
    start = time.monotonic()
    api.deadline = start + MAX_SECONDS
    started = stamp()
    def get(path):
        if time.monotonic() - start > MAX_SECONDS:
            raise TimeoutError('Collection deadline exceeded')
        return api.request(path)
    try:
        pool = get(POOL_PATH + ref['name'])
        if pool['metadata']['uid'] != ref['uid']:
            raise ValueError('Referenced NodePool identity changed')
        raw = {key:list_all(api,path) for key,path in (
            ('nodes','/api/v1/nodes'), ('pods','/api/v1/pods'),
            ('claims','/apis/resource.k8s.io/v1/resourceclaims'),
            ('slices','/apis/resource.k8s.io/v1/resourceslices'))}
        s = {key:v['items'] for key,v in raw.items()}
        s.update(pool=pool,collectionStartedAt=started,telemetry=[],warnings=[],
                 sourceVersions={key:v['metadata']['resourceVersion'] for key,v in raw.items()})
        s['sourceVersions']['nodepool'] = pool['metadata']['resourceVersion']
        try:
            s['telemetry'] = telemetry(prometheus,api.deadline)
        except Exception as exc:
            s['warnings'].append('Telemetry unavailable: ' + type(exc).__name__)
        again = get(POOL_PATH + ref['name'])
        if again['metadata']['uid'] != ref['uid'] or again.get('status',{}).get('nodes') != pool.get('status',{}).get('nodes'):
            raise ValueError('NodePool membership changed during collection')
        if time.monotonic() - start > MAX_SECONDS:
            raise TimeoutError('Collection deadline exceeded')
        s.update(observedAt=stamp(),observedEpoch=time.time())
        return s
    finally:
        api.deadline = None


def success_status(snapshot, obj):
    ref = obj['spec']['nodePoolRef']
    if snapshot['pool']['metadata']['uid'] != ref['uid'] or snapshot['pool']['metadata']['name'] != ref['name']:
        raise ValueError('Referenced NodePool identity changed')
    p = pool_console.project(snapshot)
    observed = dt.datetime.fromisoformat(p['observedAt'].replace('Z','+00:00'))
    started = dt.datetime.fromisoformat((p['collectionStartedAt'] or p['observedAt']).replace('Z','+00:00'))
    expiry = min(observed,started) + dt.timedelta(seconds=60)
    # Conservatively bound the entire observation by the oldest fresh telemetry
    # sample, including samples not displayed. Never extend measured freshness.
    if any(r['usedGiB'] is not None or r['freeGiB'] is not None for r in p['rows']):
        for series in snapshot.get('telemetry',[]):
            if series.get('values'):
                age=snapshot['observedEpoch']-float(series['values'][-1][0])
                if math.isfinite(age) and 0<=age<=60:
                    expiry=min(expiry,observed+dt.timedelta(seconds=60-age))
    status = {'phase': 'Partial' if p['summary']['unknown'] else 'Observed',
              'observedGeneration':obj['metadata']['generation'],
              'observedAt':p['observedAt'], 'validUntil':expiry.isoformat().replace('+00:00','Z'),
              'lastAttemptAt':stamp(), 'collectionStartedAt':p['collectionStartedAt'],
              'nodeCount':p['nodeCount'], 'gpuNodeCount':p['gpuNodeCount'],
              'summary':p['summary'], 'resources':p['rows'], 'sourceVersions':p['sourceVersions'],
              'warnings':p['warnings'], 'atomicSnapshot':False}
    status.update(project_reservations(snapshot,p['rows']))
    if len(json.dumps(status, allow_nan=False).encode()) > 500000:
        raise ValueError('Projected status exceeds size limit')
    return status


def failure_status(obj, code):
    old = obj.get('status', {})
    result = {'phase':'Unknown', 'observedGeneration':obj['metadata']['generation'],
              'lastAttemptAt':stamp(), 'errorCode':code,
              'reservationState':'Unknown', 'atomicSnapshot':False}
    previous = old.get('observedAt') or old.get('lastSuccessfulObservationAt')
    if previous:
        result['lastSuccessfulObservationAt'] = previous
    return result


def status_patch(obj, status):
    return [{'op':'test','path':'/metadata/uid','value':obj['metadata']['uid']},
            {'op':'test','path':'/metadata/resourceVersion','value':obj['metadata']['resourceVersion']},
            {'op':'test','path':'/spec','value':obj['spec']},
            {'op':'add','path':'/status','value':status}]


def reconcile(api, name, prometheus):
    path = OBJECT_PATH + '/' + name
    obj = api.request(path)
    try:
        status = success_status(collect(api,obj['spec']['nodePoolRef'],prometheus),obj)
    except Exception as exc:
        status = failure_status(obj, type(exc).__name__)
    result = api.request(path + '/status', data=status_patch(obj,status))
    return result


def main():
    token_dir = '/var/run/secrets/kubernetes.io/serviceaccount/'
    api = API('https://kubernetes.default.svc', token_dir+'ca.crt', token_dir+'token', 'gpu-pool')
    prom = os.environ['PROMETHEUS_URL']
    while True:
        try:
            result = reconcile(api,'gpu-pool',prom)
            status = result['status']
            print(json.dumps({'at':stamp(),'phase':status['phase'],'summary':status.get('summary'),
                              'errorCode':status.get('errorCode')}),flush=True)
            if status['phase'] in ('Observed','Partial'):
                Path('/tmp/fresh').touch()
        except Exception as exc:
            print(json.dumps({'at':stamp(),'writeError':type(exc).__name__}),flush=True)
        Path('/tmp/alive').touch()
        time.sleep(10)


if __name__ == '__main__': main()
