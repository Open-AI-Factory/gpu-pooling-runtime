"""Bounded GET/log-only KAI decision capture. Never schedules or re-scores."""
import argparse
import copy
import datetime as dt
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'gpu-execution-ui'))
import decision_trace

NS = 'ai-workflows'
KUBECONFIG = os.environ.get('KUBECONFIG', str(Path.home() / '.kube' / 'config'))
PREFIX = 'gpu.platform.io/'
KIND = 'GpuSchedulingDecisionEvidence'


class Client:
    def _read(self, args, raw=False):
        result = subprocess.run(['kubectl', '--kubeconfig='+KUBECONFIG,
            '--request-timeout=10s']+args, capture_output=True, text=True, timeout=15)
        if result.returncode:
            raise RuntimeError(result.stderr.strip()[:1000])
        return result.stdout if raw else (json.loads(result.stdout) if result.stdout.strip() else None)

    def get(self, resource, name=None, namespace=None, selector=None):
        return self._read(['get', resource]+([name] if name else [])+
            (['-n', namespace] if namespace else [])+(['-l', selector] if selector else [])+
            (['--ignore-not-found'] if name else [])+['-o', 'json'])

    def logs(self, name, container, namespace, since_seconds=900, tail_lines=1000, limit_bytes=1048576):
        return self._read(['logs', name, '-n', namespace, '-c', container,
            '--since='+str(since_seconds)+'s', '--tail='+str(tail_lines),
            '--limit-bytes='+str(limit_bytes), '--timestamps=false'], raw=True)


def _pod_identity(pod, name, uid):
    if not isinstance(pod, dict) or any(pod.get('metadata', {}).get(key) != value
            for key, value in (('name', name), ('namespace', NS), ('uid', uid))):
        raise ValueError('Pod absent or UID/namespace changed; use previously saved evidence')


def _pod_record(pod):
    m, spec, status = pod['metadata'], pod.get('spec', {}), pod.get('status', {})
    metadata = {k:m[k] for k in ('name','namespace','uid','resourceVersion','creationTimestamp') if k in m}
    metadata['annotations'] = {k:v for k,v in m.get('annotations',{}).items() if k in
        [PREFIX+x for x in ('run-id','decision-trace','reservation-kind','reservation-id')]}
    metadata['labels'] = {k:v for k,v in m.get('labels',{}).items()
                          if k in (PREFIX+'run-id','kai.scheduler/queue')}
    body = {k:spec[k] for k in ('nodeName','schedulerName','resourceClaims') if k in spec}
    for key in ('containers','initContainers'):
        body[key] = [{k:c[k] for k in ('name','resources') if k in c} for c in spec.get(key,[])]
    return {'metadata':metadata, 'spec':body, 'status':{k:status[k] for k in
        ('phase','resourceClaimStatuses') if k in status}}


def _claim_record(claim):
    m, status = claim.get('metadata', {}), claim.get('status', {})
    allocation = status.get('allocation', {}) or {}
    return {'metadata':{k:m[k] for k in ('name','namespace','uid','resourceVersion','ownerReferences') if k in m},
        'status':{'reservedFor':status.get('reservedFor',[]), 'allocation':{
          'devices':{'results':allocation.get('devices',{}).get('results',[])},
          'nodeSelector':allocation.get('nodeSelector')}}}


def _cuda_records(raw, uid):
    records=[]
    for line in raw.splitlines():
        try:
            row=json.loads(line)
            if not isinstance(row,dict) or row.get('podUid')!=uid or row.get('event')!='cuda-pass':
                continue
            records.append({k:row[k] for k in ('event','podUid','node','uuid','uuidSource','torchUuid',
                'bufferBytes','sum') if k in row})
        except (TypeError,ValueError):
            continue
    return '\n'.join(json.dumps(row, allow_nan=False) for row in records)


def collect(client, name, uid, previous=(), archive=None):
    if not re.fullmatch(r'[a-z0-9](?:[a-z0-9.-]{0,251}[a-z0-9])?', name):
        raise ValueError('Invalid Pod name')
    if not re.fullmatch(r'[a-zA-Z0-9-]{1,128}', uid):
        raise ValueError('Original Pod UID required')
    pod=client.get('pods',name,NS);_pod_identity(pod,name,uid)
    started=dt.datetime.now(dt.timezone.utc).isoformat()
    source={'collectionStartedAt':started, 'logWindowSeconds':900,'logTailLines':1000,
            'logLimitBytes':1048576, 'attemptRetentionLimit':4, 'warnings':[],
            'meaning':'Current log fetch; retained attempts have their own logSource. Not complete history or a reservation preview'}
    run_id=pod['metadata'].get('annotations',{}).get(PREFIX+'run-id')
    attempts=[]
    if archive is not None:
        attempts,source['archive']=archive.lookup(pod)
    if attempts:
        source['meaning']='Durable KAI records, with current API allocation/CUDA observation'
    elif (pod['metadata'].get('annotations',{}).get(PREFIX+'decision-trace')=='v1'
            and isinstance(run_id,str) and run_id.startswith('ui-')):
        try:
            listing=client.get('pods',namespace='kai-scheduler',selector='app=kai-scheduler-default')
            schedulers=[p for p in listing['items'] if p.get('status',{}).get('phase')=='Running'
                and any(c.get('name')=='kai-scheduler-default' for c in p.get('spec',{}).get('containers',[]))]
            if len(schedulers)!=1:raise ValueError('scheduler-pod-not-unique')
            scheduler=schedulers[0];meta=scheduler['metadata']
            raw=client.logs(meta['name'],'kai-scheduler-default','kai-scheduler')
            after=client.get('pods',namespace='kai-scheduler',selector='app=kai-scheduler-default')
            if not any(p['metadata'].get('uid')==meta['uid'] and p['metadata']['name']==meta['name'] for p in after['items']):
                raise ValueError('Scheduler UID changed while reading logs')
            source.update(schedulerPod=meta['name'],schedulerPodUID=meta['uid'],
                schedulerImages=[c.get('image') for c in scheduler['spec']['containers']],
                schedulerRestarts=[c.get('restartCount') for c in scheduler.get('status',{}).get('containerStatuses',[])],
                logPossiblyTruncated=len(raw.encode())>=1048576-4096 or len(raw.splitlines())>=1000)
            attempts=decision_trace.collect(raw,run_id,uid,previous)
        except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
            source['warnings'].append('KAI log unavailable: '+str(exc)[:500])
            attempts=decision_trace.collect('',run_id,uid,previous)
    else:
        source['warnings'].append('Pod was not submitted with a supported KAI trace run ID; no scores inferred')
    if not attempts:
        source['warnings'].append('No matching KAI decision in retained log window; missing is not score zero')
    old={(e.get('session'),e.get('attempt'),e.get('revision')):e for e in previous}
    for attempt in attempts:
        previous_event=old.get((attempt['session'],attempt['attempt'],attempt['revision']))
        if previous_event is not None:
            attempt['logSource']=copy.deepcopy(previous_event.get('logSource',{'status':'unknown-original-source'}))
        else:
            attempt.setdefault('logSource',{key:copy.deepcopy(source[key]) for key in ('schedulerPod','schedulerPodUID',
                'schedulerImages','schedulerRestarts','logPossiblyTruncated') if key in source})
            attempt['logSource'].setdefault('observedAt',started)
    claim_names=set()
    for record in pod.get('spec',{}).get('resourceClaims',[])+pod.get('status',{}).get('resourceClaimStatuses',[]):
        if record.get('resourceClaimName'):claim_names.add(record['resourceClaimName'])
    claims=[]
    for claim_name in sorted(claim_names):
        obj=client.get('resourceclaims',claim_name,NS)
        if obj:claims.append(_claim_record(obj))
    slices=[]
    if claim_names:
        try:
            slices=client.get('resourceslices')['items']
            if len(slices)>4096:raise ValueError('ResourceSlice count exceeds observation bound')
        except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
            source['warnings'].append('Device metadata unavailable: '+str(exc)[:500])
            slices=[]
    cuda=''
    statuses=pod.get('status',{}).get('containerStatuses',[])
    if any(c.get('name')=='cuda' and ('running' in c.get('state',{}) or 'terminated' in c.get('state',{})) for c in statuses):
        try:cuda=_cuda_records(client.logs(name,'cuda',NS,tail_lines=200,limit_bytes=65536),uid)
        except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
            source['warnings'].append('CUDA identity log unavailable: '+str(exc)[:500])
    endpod=client.get('pods',name,NS);_pod_identity(endpod,name,uid)
    if pod.get('spec',{}).get('nodeName')!=endpod.get('spec',{}).get('nodeName'):
        raise ValueError('Pod binding changed during collection; query again')
    return {'schema':1,'kind':KIND,'observedAt':dt.datetime.now(dt.timezone.utc).isoformat(),
        'pod':_pod_record(pod),'claims':claims,'slices':slices,'attempts':attempts,
        'cudaLog':cuda,'source':source}


def save(path, value):
    text=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    with Path(path).open('x',encoding='utf-8') as stream:stream.write(text)


def load(path):
    path=Path(path)
    if path.stat().st_size>8*1024*1024:raise ValueError('Evidence file exceeds 8 MiB')
    value=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value,dict) or value.get('kind')!=KIND or value.get('schema')!=1:
        raise ValueError('Unsupported decision evidence file')
    if not all(isinstance(value.get(k),list) for k in ('claims','slices','attempts')) or not isinstance(value.get('pod'),dict):
        raise ValueError('Incomplete decision evidence file')
    return value


def merge_previous(value, earlier):
    """Join saved decisions only; current allocation/Pod/CUDA never comes from old evidence."""
    def identity(record):
        meta=record.get('pod',{}).get('metadata',{})
        return tuple(meta.get(key) for key in ('namespace','name','uid'))+(meta.get('annotations',{}).get(PREFIX+'run-id'),)
    expected=identity(value)
    if not all(expected) or identity(earlier)!=expected:
        raise ValueError('Saved evidence Pod/trace identity differs; no join')
    def timestamp(record):
        parsed=dt.datetime.fromisoformat(record['observedAt'].replace('Z','+00:00'))
        if parsed.utcoffset() is None:raise ValueError('Evidence timestamp timezone missing')
        return parsed
    if timestamp(earlier)>timestamp(value):raise ValueError('Previous evidence is newer than the observation')
    joined=copy.deepcopy(value)
    events=sorted(value['attempts']+earlier['attempts'],key=lambda e:e.get('revision',0))
    joined['attempts']=decision_trace.collect('',expected[3],expected[2],events)
    joined.setdefault('source',{})['previousEvidenceAt']=earlier['observedAt']
    joined['source'].setdefault('warnings',[]).append('Decision attempts include saved observations of the same Pod UID; allocation is from this observation only')
    return joined


def report(value, replay=False):
    import pool_decision
    source=copy.deepcopy(value.get('source',{}))
    source.update(observedAt=value.get('observedAt'),replay=replay)
    result=pool_decision.project(value['pod'],value['attempts'],value['claims'],value['slices'],
        cuda_log=value.get('cudaLog',''),source=source)
    execution=value.get('executionEvidence')
    if execution:
        if any(execution['pod'].get(k)!=result['pod'].get(k) for k in ('uid','namespace','name','runID')):
            raise ValueError('Historical execution identity differs from this Pod')
        result['executionEvidence']=copy.deepcopy(execution)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description='Read actual KAI decisions and current allocation; does not schedule.')
    parser.add_argument('pod',nargs='?');parser.add_argument('--uid')
    parser.add_argument('--watch',action='store_true');parser.add_argument('--json',action='store_true')
    parser.add_argument('--save',metavar='FILE',help='Save one observation before cleanup; refuses overwrite')
    parser.add_argument('--from-file',metavar='FILE',help='Replay saved evidence without contacting Kubernetes')
    parser.add_argument('--previous-file',metavar='FILE',help='Retain earlier saved KAI attempts of exactly the same Pod UID')
    parser.add_argument('--archive-db',metavar='FILE',help='Local durable decision archive')
    parser.add_argument('--from-archive',action='store_true',help='Replay last saved observation by --uid, including deleted Pods')
    parser.add_argument('--archive-status',action='store_true',help='Show automatic collector health and saved jobs')
    args=parser.parse_args(argv)
    if args.archive_status:
        from decision_archive import Archive,DEFAULT_DB
        try:print(json.dumps(Archive(args.archive_db or DEFAULT_DB,readonly=True).summary(),ensure_ascii=False,indent=2));return 0
        except (ValueError,OSError) as exc:print('Archive unavailable: '+str(exc),file=sys.stderr);return 1
    if args.from_archive and (args.from_file or args.watch or not args.uid):parser.error('--from-archive requires --uid and cannot use --from-file/--watch')
    if args.from_file and (args.pod or args.uid or args.watch):parser.error('--from-file cannot be combined with live options')
    if not args.from_file and not args.from_archive and (not args.pod or not args.uid):parser.error('Live query requires Pod name and original --uid')
    if args.watch and args.save:parser.error('Use a separate one-shot --save while watching')
    try:
        previous=[]
        from decision_archive import Archive,DEFAULT_DB
        archive_path=Path(args.archive_db or DEFAULT_DB)
        archive=Archive(archive_path,readonly=True) if archive_path.is_file() else None
        if args.from_archive and archive is None:raise ValueError('Automatic archive does not exist')
        earlier=load(args.previous_file) if args.previous_file else None
        while True:
            if args.from_archive:
                value=archive.snapshot(args.uid)
                if args.pod and value['pod']['metadata']['name']!=args.pod:raise ValueError('Archive Pod name/UID mismatch')
            else:value=load(args.from_file) if args.from_file else collect(Client(),args.pod,args.uid,previous,archive=archive)
            if earlier is not None:value=merge_previous(value,earlier)
            result=report(value,replay=bool(args.from_file or args.from_archive))
            if args.save:save(args.save,value)
            if args.json:print(json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)
            else:
                import pool_decision
                if args.watch:print('\x1b[2J\x1b[H',end='')
                print(pool_decision.render(result),flush=True)
            if not args.watch:return 0
            previous=value['attempts'];time.sleep(5)
    except KeyboardInterrupt:return 0
    except (ValueError,KeyError,TypeError,OSError,RuntimeError,subprocess.SubprocessError) as exc:
        print('Decision observation failed: '+str(exc),file=sys.stderr);return 1


if __name__=='__main__':sys.exit(main())
