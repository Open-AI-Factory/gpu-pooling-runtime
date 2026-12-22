"""Read actual opt-in KAI decision log records; never re-evaluate policy."""
import copy
import json
import math
import time
import urllib.parse


ANNOTATION = 'gpu.platform.io/decision-trace'
MAX_LOG = 1024 * 1024
OUTCOMES = {'evaluating','provisional','no_fit','bind_submitted','commit_failed','rolled_back','pipelined','domain_error','domain_empty'}


def _validate(e, run_id, uid):
    if (not isinstance(e,dict) or e.get('schema') != 1 or
            e.get('runID') != run_id or e.get('podUID') != uid or
            e.get('namespace') != 'ai-workflows' or not isinstance(e.get('session'),str)):
        return False
    return len(e['session']) <= 128 and bool(e['session'])


def _attempt(e):
    if any(type(e.get(k)) is not int or e[k]<1 for k in ('attempt','revision')):
        return False
    if e.get('outcome') not in OUTCOMES or not isinstance(e.get('timestamp'),str):
        return False
    if not isinstance(e.get('nodes'),list) or len(e['nodes'])>64:
        return False
    seen=set()
    for n in e['nodes']:
        if (not isinstance(n,dict) or not isinstance(n.get('node'),str) or n['node'] in seen or
                n.get('fit') not in ('passed','rejected','not_evaluated') or
                type(n.get('rank')) is not int or not isinstance(n.get('scores'),list) or len(n['scores'])>32):
            return False
        seen.add(n['node'])
        for v in [n.get('total')]+[s.get('value') for s in n['scores'] if isinstance(s,dict)]:
            if v is not None and (type(v) not in (int,float) or not math.isfinite(v)):
                return False
        if any(not isinstance(s,dict) or not isinstance(s.get('callback'),str) for s in n['scores']):
            return False
    return True


def collect(log, run_id, uid, previous=()):
    """Keep the latest four attempts, keyed by real session/attempt and Pod UID."""
    attempts={}
    for e in previous:
        if _validate(e,run_id,uid) and _attempt(e):
            attempts[(e['session'],e['attempt'])]=copy.deepcopy(e)
    domains=[]
    for line in log.splitlines():
        if line.lstrip().startswith('{'):
            try:
                outer=json.loads(line)
                line=outer.get('msg','') if isinstance(outer,dict) else ''
            except ValueError:
                continue
        for marker in ('KAI_DECISION_TRACE ', 'KAI_DECISION_DOMAIN '):
            if marker not in line:
                continue
            payload=line.split(marker,1)[1]
            if len(payload.encode())>128*1024:
                continue
            try:
                e,_=json.JSONDecoder().raw_decode(payload)
                if not _validate(e,run_id,uid):
                    continue
                if marker=='KAI_DECISION_DOMAIN ':
                    if (type(e.get('sequence')) is int and isinstance(e.get('output'),list) and
                            isinstance(e.get('input'),list) and len(e['output'])<=16 and
                            all(isinstance(s,list) and len(s)<=64 and all(isinstance(n,str) for n in s) for s in e['output'])):
                        domains.append(e)
                    continue
                if not _attempt(e):
                    continue
                key=(e['session'],e['attempt'])
                old=attempts.get(key)
                if old and old['revision']>e['revision']:
                    continue
                e['domains']=(old or {}).get('domains',[])
                attempts[key]=e
            except (ValueError,TypeError,KeyError):
                continue
    for domain in domains:
        if (domain.get('error') or not domain['output']) and isinstance(domain.get('timestamp'),str):
            event=copy.deepcopy(domain)
            event.update(attempt=domain['sequence'],revision=1,stage='domain',
                outcome='domain_error' if domain.get('error') else 'domain_empty',
                reason=domain.get('error') or 'no_candidate_domains',
                nodes=[{'node':n,'rank':0,'scores':[],'fit':'not_evaluated','predicates':[]} for n in domain['input'][:64]],
                domains=[domain],candidateCount=len(domain['input']))
            attempts[(event['session'],event['attempt'])]=event
    for e in attempts.values():
        matching=[d for d in domains if d['session']==e['session'] and d['sequence']<e['attempt']]
        if matching:
            e['domains']=sorted(matching,key=lambda d:d['sequence'])[-8:]
        e.setdefault('domains',[])
    kept=sorted(attempts.values(),key=lambda e:(e['timestamp'],e['attempt']))[-4:]
    # Logs are bounded independently; do not let attached domain context exceed
    # the durable ConfigMap budget when several large attempts are retained.
    while len(json.dumps(kept).encode())>256*1024:
        if any(e.get('domains') for e in kept):
            for e in kept:
                e['domains']=[];e['truncated']=True
        elif len(kept)>1:
            kept.pop(0)
        else:
            kept[0]['nodes']=kept[0]['nodes'][:max(1,len(kept[0]['nodes'])//2)]
            kept[0]['truncated']=True
    return kept


def scheduler_log(kube):
    """Read only the selected KAI scheduler container, with a fixed byte/time bound."""
    base='/api/v1/namespaces/kai-scheduler/pods'
    listing=kube.request('GET',base+'?'+urllib.parse.urlencode({'labelSelector':'app=kai-scheduler-default','fieldSelector':'status.phase=Running'}))
    # Exact label is checked again against the observed deployment during rollout.
    pods=listing.get('items',[])
    pods=[p for p in pods if p.get('status',{}).get('phase')=='Running' and
          any(c.get('name')=='kai-scheduler-default' for c in p.get('spec',{}).get('containers',[]))]
    if len(pods)!=1:
        raise ValueError('scheduler-pod-not-unique')
    p=pods[0]
    # Kubernetes limitBytes cuts from the beginning of the selected window.
    # Select its recent tail first so startup logs cannot hide new decisions.
    params={'container':'kai-scheduler-default','sinceSeconds':900,'tailLines':1000,'limitBytes':MAX_LOG,'timestamps':'false'}
    log=kube.request('GET',base+'/'+urllib.parse.quote(p['metadata']['name'],safe='')+'/log?'+urllib.parse.urlencode(params),text=True)
    return log, {'schedulerPodUID':p['metadata']['uid'],'logWindowSeconds':900,'logTailLines':1000,
                 'logPossiblyTruncated':len(log.encode())>=MAX_LOG-4096 or len(log.splitlines())>=1000}


def vector(records):
    result=[];stamp=time.time()
    for r in records:
        run_id=r['input']['run_id']
        emitted=False
        for p in r.get('pods',{}).values():
            attempts=p.get('scheduler_decisions',[])
            if not attempts:
                continue
            e=attempts[-1]
            domains=e.get('domains',[])
            domain_text='; '.join(d.get('callback','')+': '+json.dumps(d['output'],ensure_ascii=False,separators=(',',':')) for d in domains)[-2048:]
            for n in e['nodes'] or [{'node':'후보 없음','rank':0,'scores':[], 'fit':'not_evaluated'}]:
                callback_scores=', '.join(s['callback']+'='+('오류' if s.get('error') else str(s['value'])) for s in n['scores'])[:2048]
                actual=p.get('node') or ''
                match='unknown'
                if e['outcome']=='bind_submitted' and actual:
                    match='match' if actual==e.get('selectedNode') else 'mismatch'
                metric={'__name__':'gpu_ui_decisions','run_id':run_id,'pod':p.get('name',''),
                    'session':e['session'],'attempt':str(e['attempt']),'node':n['node'],
                    'rank':str(n['rank']) if n['rank'] else '미평가',
                    'total':str(n['total']) if n.get('total') is not None else '미수집',
                    'scores':callback_scores or '점수 콜백 없음','filter':n['fit'],
                    'reason':n.get('reason') or n.get('scoreError') or e.get('reason') or '',
                    'selected':'선택' if n['node']==e.get('selectedNode') else '',
                    'outcome':e['outcome'],'actual_node':actual or '미배치','bind_match':match,
                    'domains':domain_text or '영역 기록 없음',
                    'completeness':'일부 기록' if e.get('truncated') or p.get('scheduler_log',{}).get('logPossiblyTruncated') else '관측된 시도',
                    'observed_at':e['timestamp']}
                result.append({'metric':metric,'value':[stamp,'1']});emitted=True
                if len(result)>=2000:
                    return {'status':'success','data':{'resultType':'vector','result':result},'warnings':['display row limit reached']}
        if not emitted and r.get('decision_trace_version') == 1:
            result.append({'metric':{'__name__':'gpu_ui_decisions','run_id':run_id,'outcome':'not_recorded',
                'reason':'새 기록 기능 활성화 후 제출한 UI 실험부터 수집','node':'미수집','filter':'not_evaluated','bind_match':'unknown'},'value':[stamp,'1']})
    if not result:
        result=[{'metric':{'__name__':'gpu_ui_decisions','run_id':'실행 없음','outcome':'not_recorded'},'value':[stamp,'1']}]
    return {'status':'success','data':{'resultType':'vector','result':result}}
