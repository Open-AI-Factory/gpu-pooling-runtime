#!/usr/bin/env python3
"""Operator console for one exclusive GPU or MIG DRA reservation using an unchanged KAI."""
import argparse
import datetime as dt
import hashlib
import json
import re
import subprocess
import sys
import time
import os
from pathlib import Path

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
for folder in ['gpu-pool-cli','gpu-resource-pool']:
    sys.path.insert(0,str(HERE.parent/folder))
import pool_console
from reservation_status import project_reservations, validate_execution_contract

NS='ai-workflows'
LABEL='gpu.platform.io/reservation'
PREFIX='gpu.platform.io/'
from reservation_contract import IMAGE, GATE, SIGNAL, CUDA, MIG_PROBE, cuda_for_probe, template_for_kind, validate_mig_claim
from reservation_contract import (COMPUTE_DEVICE_CLASS, validate_compute_claim,
    validate_compute_device_class, compute_capacity_ok)
KUBECONFIG = os.environ.get('KUBECONFIG', str(Path.home() / '.kube' / 'config'))


def iso(epoch):
    return dt.datetime.fromtimestamp(epoch,dt.timezone.utc).isoformat().replace('+00:00','Z')

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def snapshot_content(s):
    """Conservative semantic precheck, not an atomic scheduling transaction."""
    def ordered(rows):return sorted(rows,key=lambda x:json.dumps(x,sort_keys=True))
    nodes=[{'uid':n['metadata']['uid'],'name':n['metadata']['name'],
            'labels':n['metadata'].get('labels',{}),'spec':n.get('spec',{}),
            'allocatable':n.get('status',{}).get('allocatable',{}),
            'ready':[c.get('status') for c in n.get('status',{}).get('conditions',[]) if c['type']=='Ready']}
           for n in s['nodes']]
    pods=[{'uid':p['metadata']['uid'],'name':p['metadata']['name'],'namespace':p['metadata'].get('namespace'),
           'spec':p['spec'],'deleting':bool(p['metadata'].get('deletionTimestamp'))}
          for p in s['pods'] if p.get('status',{}).get('phase') not in ('Succeeded','Failed') and
          (p['spec'].get('resourceClaims') or any(any(k.startswith('nvidia.com/') for k in c.get('resources',{}).get('requests',{})) for c in p['spec'].get('containers',[])))]
    claims=[{'metadata':{k:c['metadata'].get(k) for k in ['uid','name','namespace','deletionTimestamp']},
             'spec':c.get('spec'), 'allocation':c.get('status',{}).get('allocation'),
             'reservedFor':c.get('status',{}).get('reservedFor')} for c in s['claims']]
    return {'poolUid':s['pool']['metadata']['uid'],'poolSpec':s['pool']['spec'],
            'members':s['pool'].get('status',{}).get('nodes'),
            'nodes':ordered(nodes),'pods':ordered(pods),'claims':ordered(claims),
            'slices':ordered([{'uid':v['metadata']['uid'],'spec':v['spec']} for v in s['slices']])}

def snapshot_version(s,now):
    return 'v1:%d:%s'%(int(now),digest(snapshot_content(s)))

def validate_snapshot(s,token,now):
    parts=token.split(':')
    if len(parts)!=3 or parts[0]!='v1' or not parts[1].isdigit() or not re.fullmatch('[0-9a-f]{64}',parts[2]):
        raise ValueError('Invalid snapshot token; run candidates again')
    if not 0<=now-int(parts[1])<=60:raise ValueError('StaleSnapshot: observation expired; re-query')
    if parts[2]!=digest(snapshot_content(s)):raise ValueError('StaleSnapshot: resource state changed; re-query')

def build_pod(name,pool_uid,version,now,ttl,seconds,kind='gpu'):
    template=template_for_kind(kind)
    probe=MIG_PROBE if kind in ('mig','compute') else None
    if not re.fullmatch(r'pool-r-[a-z0-9](?:[a-z0-9-]{0,40}[a-z0-9])?',name):raise ValueError('Use pool-r- prefix, lowercase letters/digits/hyphens, max 49 characters')
    if type(ttl) is not int or not 60<=ttl<=180 or type(seconds) is not int or not 10<=seconds<=60:
        raise ValueError('TTL must be 60..180 seconds, run time 10..60 seconds')
    expires=iso(now+ttl)
    env=[{'name':'POD_UID','valueFrom':{'fieldRef':{'fieldPath':'metadata.uid'}}}]
    sec={'allowPrivilegeEscalation':False,'capabilities':{'drop':['ALL']}}
    gate={'name':'reservation-gate','image':IMAGE,'imagePullPolicy':'IfNotPresent',
          'command':['python','-u','-c',GATE],'env':env+[
            {'name':'EXPIRES_AT','value':expires},{'name':'RESERVATION_TTL','value':str(ttl)},
            {'name':'NVIDIA_VISIBLE_DEVICES','value':'void'}],
          'resources':{'requests':{'cpu':'10m','memory':'32Mi'},'limits':{'cpu':'100m','memory':'128Mi'}},
          'volumeMounts':[{'name':'control','mountPath':'/pool-control'}],'securityContext':sec}
    cuda={'name':'cuda','image':IMAGE,'imagePullPolicy':'IfNotPresent','command':['python','-u','-c',cuda_for_probe(kind,probe)],
          'env':env+[{'name':'NVIDIA_VISIBLE_DEVICES','value':'void'},{'name':'RUN_SECONDS','value':str(seconds)},
                     {'name':'NODE_NAME','valueFrom':{'fieldRef':{'fieldPath':'spec.nodeName'}}}],
          'resources':{'requests':{'cpu':'100m','memory':'512Mi'},'limits':{'cpu':'1','memory':'2Gi'},'claims':[{'name':'gpu'}]},
          'securityContext':sec}
    pod={'apiVersion':'v1','kind':'Pod','metadata':{'name':name,'namespace':NS,
      'labels':{LABEL:'hold-v1','kai.scheduler/queue':'ai-factory-training',PREFIX+'run-id':name},
      'annotations':{PREFIX+'reservation-id':name,PREFIX+'pool-uid':pool_uid,
         PREFIX+'reservation-expires-at':expires,PREFIX+'reservation-snapshot':version,
         PREFIX+'decision-trace':'v1',PREFIX+'run-id':'ui-'+name}},
      'spec':{'schedulerName':'kai-scheduler','runtimeClassName':'nvidia','restartPolicy':'Never',
        'automountServiceAccountToken':False,'priorityClassName':'ui-llm-0928072331-priority',
        'preemptionPolicy':'Never','terminationGracePeriodSeconds':5,'activeDeadlineSeconds':ttl+seconds+60,
        'resourceClaims':[{'name':'gpu','resourceClaimTemplateName':template}],
        'securityContext':{'runAsNonRoot':True,'runAsUser':1000,'runAsGroup':1000,'fsGroup':1000,'seccompProfile':{'type':'RuntimeDefault'}},
        'initContainers':[gate],'containers':[cuda],'volumes':[{'name':'control','emptyDir':{'sizeLimit':'1Mi'}}]}}
    if kind in ('mig','compute'):pod['metadata']['annotations'].update({PREFIX+'reservation-kind':kind,PREFIX+'reservation-probe':probe})
    return pod

def owned(p,uid):
    m=p['metadata']
    if m.get('uid')!=uid or m.get('namespace')!=NS or m.get('labels',{}).get(LABEL)!='hold-v1' or m.get('annotations',{}).get(PREFIX+'reservation-id')!=m['name']:
        raise ValueError('Pod ownership/UID mismatch; no action')
    return p

def delete_options(p,uid):
    owned(p,uid)
    return {'apiVersion':'v1','kind':'DeleteOptions','preconditions':{'uid':uid,'resourceVersion':p['metadata']['resourceVersion']},'propagationPolicy':'Foreground'}

class Client:
    def __init__(self):self.prefix=['kubectl','--kubeconfig='+KUBECONFIG,'--request-timeout=15s']
    def call(self,args,data=None,raw=False):
        result=subprocess.run(self.prefix+args,input=None if data is None else json.dumps(data),capture_output=True,text=True,timeout=25)
        if result.returncode:raise RuntimeError(result.stderr.strip()[:1500])
        return result.stdout.strip() if raw else (json.loads(result.stdout) if result.stdout.strip() else None)
    def get(self,res,name,ns=None):
        return self.call(['get',res,name]+(['-n',ns] if ns else [])+['--ignore-not-found','-o','json'])

def cluster_guard(client,cleanup=False,kind='gpu'):
    template=template_for_kind(kind)
    config=json.loads((HERE/'cluster.json').read_text())
    template_key={'mig':'migTemplateUid','compute':'computeTemplateUid'}.get(kind,'templateUid')
    sha_key={'mig':'migTemplateSpecSha','compute':'computeTemplateSpecSha'}.get(kind,'templateSpecSha')
    if not cleanup and kind=='mig' and (not config.get(template_key) or not config.get(sha_key)):
        raise ValueError('MIG template identity is not configured')
    if not cleanup and kind=='compute' and not all(config.get(key) for key in
            (template_key,sha_key,'computeDeviceClassUid','computeDeviceClassSpecSha')):
        raise ValueError('Compute template/DeviceClass identity is not configured')
    for res,name,ns,key in [('namespace','kube-system',None,'clusterUid'),('nodepools.kai.resources','default',None,'poolUid'),
                           ('queues.scheduling.run.ai','ai-factory-training',None,'queueUid'),
                           ('resourceclaimtemplate',template,NS,template_key)]:
        if cleanup and key!='clusterUid':continue
        obj=client.get(res,name,ns)
        if not obj or obj['metadata']['uid']!=config[key]:raise ValueError('Cluster/source identity changed: '+res)
        if key==template_key:
            if digest(obj['spec'])!=config[sha_key]:raise ValueError('DRA template changed')
            if kind=='mig':validate_mig_claim(obj['spec'].get('spec'))
            if kind=='compute':validate_compute_claim(obj['spec'].get('spec'))
    if not cleanup and kind=='compute':
        obj=client.get('deviceclass',COMPUTE_DEVICE_CLASS)
        if not obj or obj['metadata']['uid']!=config['computeDeviceClassUid']:
            raise ValueError('Cluster/source identity changed: compute DeviceClass')
        if digest(obj['spec'])!=config['computeDeviceClassSpecSha']:
            raise ValueError('Compute DeviceClass changed')
        validate_compute_device_class(obj['spec'])
    return config

def collect():
    s=pool_console.collect('default',KUBECONFIG)
    p=pool_console.project(s)
    return s,p

def candidates(s,p,now,kind='gpu'):
    template_for_kind(kind)
    available=[];excluded=[]
    latest={}
    for sl in s['slices']:
        spec=sl['spec'];pool=spec.get('pool',{})
        if spec.get('driver')=='gpu.nvidia.com':
            latest[pool['name']]=max(latest.get(pool['name'],-1),pool['generation'])
    devices=[(sl['spec'],device) for sl in s['slices']
             if sl['spec'].get('driver')=='gpu.nvidia.com' and
             sl['spec']['pool']['generation']==latest[sl['spec']['pool']['name']]
             for device in sl['spec'].get('devices',[])]
    for row in p['rows']:
        reason=None
        matching=[d for spec,d in devices if spec.get('nodeName')==row['node'] and d.get('name')==row['resource'] and
                  pool_console.pool_inventory._attribute(d,'uuid')==row.get('uuid')]
        device=matching[0] if len(matching)==1 else {}
        def attr(name):return pool_console.pool_inventory._attribute(device,name)
        actual=attr('type') if kind=='compute' else kind
        parent=attr('parentUUID') if actual=='mig' else None
        profile=(attr('profile') or None) if actual=='mig' else None
        if row['path']!='DRA' or len(matching)!=1 or attr('type')!=actual or actual not in ('gpu','mig'):
            reason='Only exclusive '+kind.upper()+' DRA devices match the requested kind'
        elif actual=='gpu' and not str(row.get('uuid','')).startswith('GPU-'):reason='Whole GPU identity is not observed'
        elif actual=='mig' and (not isinstance(parent,str) or not parent.strip() or parent==row.get('uuid')):
            reason='MIG parent identity is not observed'
        elif actual=='mig' and (row.get('deviceType')!=actual or row.get('parentUuid')!=parent or row.get('migProfile')!=profile):
            reason='MIG row identity differs from current ResourceSlice'
        elif kind=='compute' and (row.get('deviceType')!=actual or not compute_capacity_ok(device)):
            reason='Compute device identity or minimum 8GiB capacity is not observed'
        elif device.get('allowMultipleAllocations'):reason='Shared device accounting unsupported'
        elif row['nodeFlags']:reason='Node unavailable or tainted'
        elif row['assigned'] is None:reason='Unknown allocation'
        elif row['unassigned']!=1:reason='Already allocated'
        elif row['note']:reason=row['note']
        (excluded if reason else available).append(dict(row,**({'reason':reason} if reason else
            {'deviceType':actual,'parentUuid':parent,'migProfile':profile})))
    return {'snapshotVersion':snapshot_version(s,now),'validUntil':iso(int(now)+60),
            'candidateId':{'mig':'dra-mig-1','compute':'dra-compute-8g-1'}.get(kind,'dra-whole-1'),'candidates':available,'excluded':excluded,
            'meaning':'Observed eligible devices, NOT KAI scores or placement guarantee',
            'atomicSnapshot':False}

def record(s,p,name,uid):
    pod=next((v for v in s['pods'] if v['metadata'].get('namespace')==NS and v['metadata']['name']==name),None)
    if pod is None:raise ValueError('Pod absent; use saved evidence, do not infer driver release')
    owned(pod,uid)
    values=project_reservations(s,p['rows'])['reservations']
    return pod,next(v for v in values if v['podUid']==uid)

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['candidates','reserve','start','status','cancel','cleanup'])
    parser.add_argument('name',nargs='?');parser.add_argument('--uid');parser.add_argument('--snapshot')
    parser.add_argument('--ttl',type=int,default=120);parser.add_argument('--seconds',type=int,default=30)
    parser.add_argument('--kind',choices=['gpu','mig','compute'],default='gpu')
    parser.add_argument('--execute',action='store_true');parser.add_argument('--watch',action='store_true')
    args=parser.parse_args(argv);client=Client()
    try:
        config=cluster_guard(client,cleanup=args.action in ('cancel','cleanup'),kind=args.kind)
        if args.action in ('reserve','start','cancel','cleanup') and not args.execute:raise ValueError('Mutation requires --execute')
        if args.action!='candidates' and not args.name:raise ValueError('Reservation name required')
        if args.action in ('start','cancel','cleanup') and not args.uid:raise ValueError('Original --uid required')
        if args.action in ('cancel','cleanup'):
            # Availability/telemetry failure must not prevent stopping one's own
            # exact Pod. Deletion remains cluster + label + UID/RV guarded.
            pod=client.get('pod',args.name,NS)
            if not pod:raise ValueError('Pod absent; no deletion performed')
            owned(pod,args.uid)
            if args.action=='cleanup' and pod.get('status',{}).get('phase') not in ('Succeeded','Failed'):
                raise ValueError('Not terminal; use cancel to stop intentionally')
            client.call(['delete','--raw','/api/v1/namespaces/'+NS+'/pods/'+args.name,'-f','-'],delete_options(pod,args.uid))
            print(json.dumps({'uid':args.uid,'phase':'Releasing','note':'UID-guarded deletion requested; API and driver release require confirmation.'}))
            return 0
        while True:
            s,p=collect();now=time.time()
            if s['pool']['metadata']['uid']!=config['poolUid']:raise ValueError('NodePool identity changed')
            if args.action=='candidates':value=candidates(s,p,now,kind=args.kind)
            elif args.action=='reserve':
                if not args.snapshot:raise ValueError('--snapshot required; run candidates first')
                validate_snapshot(s,args.snapshot,now)
                if not candidates(s,p,now,kind=args.kind)['candidates']:raise ValueError('No observed available '+args.kind.upper()+' DRA candidate')
                pod=build_pod(args.name,config['poolUid'],args.snapshot,now,args.ttl,args.seconds,kind=args.kind)
                if client.get('pod',args.name,NS):raise ValueError('Name already exists; no duplicate submission')
                dry=client.call(['create','--dry-run=server','-f','-','-o','json'],pod)
                if dry['spec']['schedulerName']!='kai-scheduler' or dry['spec'].get('nodeName') or dry['spec'].get('nodeSelector') or dry['spec']['resourceClaims']!=pod['spec']['resourceClaims']:
                    raise ValueError('Admission changed scheduling contract')
                annotations=dry['metadata'].get('annotations',{})
                if (any(annotations.get(PREFIX+key)!=pod['metadata']['annotations'][PREFIX+key]
                        for key in ('run-id','decision-trace','reservation-id')) or
                    dry['metadata'].get('labels',{}).get(PREFIX+'run-id')!=args.name or
                    any(PREFIX+key in annotations for key in ('selection-trial','dra-sharing-score')) or
                    dry['spec'].get('affinity')):
                    raise ValueError('Admission changed trace identity or added a placement policy')
                if dry['metadata'].get('annotations',{}).get(PREFIX+'reservation-kind','gpu')!=args.kind:
                    raise ValueError('Admission changed reservation kind')
                if dry['metadata'].get('annotations',{}).get(PREFIX+'reservation-probe')!=pod['metadata']['annotations'].get(PREFIX+'reservation-probe'):
                    raise ValueError('Admission changed reservation probe version')
                validate_execution_contract(dry,pod['metadata']['annotations'][PREFIX+'reservation-expires-at'],args.kind)
                # Check again after dry-run. This still is not a multi-object lock.
                fresh,_=collect();validate_snapshot(fresh,args.snapshot,time.time())
                made=client.call(['create','-f','-','-o','json'],pod)
                value={'name':made['metadata']['name'],'uid':made['metadata']['uid'],'phase':'Pending',
                       'expiresAt':pod['metadata']['annotations'][PREFIX+'reservation-expires-at'],'note':'Request submitted. Query status to confirm actual reservation.'}
            else:
                pod=next((v for v in s['pods'] if v['metadata'].get('namespace')==NS and v['metadata']['name']==args.name),None)
                if not pod:raise ValueError('Pod not found; absence alone is not driver return evidence')
                uid=args.uid or pod['metadata']['uid'];pod,value=record(s,p,args.name,uid)
                requested_kind=pod['metadata'].get('annotations',{}).get(PREFIX+'reservation-kind','gpu')
                if requested_kind!=args.kind:raise ValueError('Reservation kind differs; use --kind '+requested_kind)
                if args.action=='start':
                    if value['phase']!='Reserved':raise ValueError('Only Reserved may start; currently '+value['phase'])
                    value={'uid':uid,'signal':client.call(['exec','-n',NS,args.name,'-c','reservation-gate','--','python','-c',SIGNAL,uid],raw=True)}
            print(json.dumps(value,ensure_ascii=False,indent=2),flush=True)
            if not (args.watch and args.action=='status'):break
            time.sleep(5)
    except (ValueError,RuntimeError,OSError,subprocess.SubprocessError,StopIteration) as exc:
        print(type(exc).__name__+': '+str(exc),file=sys.stderr);return 1
    return 0

if __name__=='__main__':sys.exit(main())
