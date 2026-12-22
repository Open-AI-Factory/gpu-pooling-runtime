"""Durable, local KAI trace archive. No scheduling or Kubernetes mutations."""
import contextlib
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'gpu-execution-ui'))
import decision_trace

DEFAULT_DB=Path.home()/'.local/state/gpu-pool-decisions/decisions.sqlite3'
TIMESTAMP=re.compile(r'^([0-9]{4}-[0-9T:Z.+-]+) ')


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def age(timestamp):
    return (dt.datetime.now(dt.timezone.utc)-parse_time(timestamp)).total_seconds()


def parse_time(timestamp):
    # Kubernetes uses nanoseconds; Python 3.9 accepts only millisecond/microsecond fractions.
    timestamp=re.sub(r'\.(\d+)',lambda m:'.'+(m[1]+'000000')[:6],timestamp)
    value=dt.datetime.fromisoformat(timestamp.replace('Z','+00:00'))
    if value.utcoffset() is None:raise ValueError('Timestamp requires timezone')
    return value


class Archive:
    def __init__(self,path=DEFAULT_DB,readonly=False):
        self.path=Path(path).resolve();self.readonly=readonly
        if readonly:
            if not self.path.is_file():raise FileNotFoundError(str(self.path))
            return
        self.path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        with self.connect() as db:
            db.executescript('''
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS events (
                  digest TEXT PRIMARY KEY, uid TEXT, namespace TEXT, pod TEXT, run_id TEXT,
                  timestamp TEXT, body TEXT, source TEXT, stored_at TEXT);
                CREATE INDEX IF NOT EXISTS by_uid ON events(uid,timestamp);
                CREATE TABLE IF NOT EXISTS observations (uid TEXT PRIMARY KEY, body TEXT);
                CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, body TEXT);
                CREATE TABLE IF NOT EXISTS issues (
                  id INTEGER PRIMARY KEY, code TEXT, start TEXT, end TEXT, detail TEXT, uid TEXT);
            ''')
        if os.name!='nt':self.path.chmod(0o600)

    @contextlib.contextmanager
    def connect(self):
        uri=self.path.as_uri()+'?mode=ro' if self.readonly else str(self.path)
        db=sqlite3.connect(uri,uri=self.readonly,timeout=10)
        try:
            with db:yield db
        finally:db.close()

    def get_meta(self,name,default=None):
        with self.connect() as db:row=db.execute('SELECT body FROM metadata WHERE name=?',(name,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_meta(self,name,value):
        with self.connect() as db:db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',(name,json.dumps(value)))

    def issue(self,code,start,end,detail,uid=None):
        with self.connect() as db:
            # Coalesce repeated failures instead of growing the archive every polling tick.
            row=db.execute('SELECT id,code,uid,detail FROM issues ORDER BY id DESC LIMIT 1').fetchone()
            if row and (row[1],row[2],row[3])==(code,uid,detail):
                db.execute('UPDATE issues SET end=? WHERE id=?',(end,row[0]))
            else:db.execute('INSERT INTO issues(code,start,end,detail,uid) VALUES (?,?,?,?,?)',(code,start,end,detail,uid))

    def issues(self,uid=None,since=None):
        query='SELECT code,start,end,detail,uid FROM issues WHERE (uid IS NULL OR uid=?)'
        params=[uid]
        if since:query+=' AND end>=?';params.append(since)
        with self.connect() as db:rows=db.execute(query+' ORDER BY id DESC LIMIT 20',params).fetchall()
        return [dict(zip(('code','from','to','detail','uid'),r)) for r in rows]

    def ingest(self,raw,source):
        """Persist complete validated trace records only; never save general container output."""
        added=0;last_timestamp=None;invalid=0
        source={k:v for k,v in source.items() if k in ('schedulerPod','schedulerPodUID','schedulerImages','schedulerRestarts')}
        with self.connect() as db:
            for original in raw.splitlines(keepends=True):
                if not original.endswith('\n'):continue # byte-limit partial line is retried by the cursor
                line=original.rstrip('\r\n');match=TIMESTAMP.match(line)
                if match:last_timestamp=match[1];line=line[match.end():]
                if line.lstrip().startswith('{'):
                    try:line=json.loads(line).get('msg','')
                    except (ValueError,AttributeError):continue
                if not isinstance(line,str):continue
                marker=next((m for m in ('KAI_DECISION_TRACE ','KAI_DECISION_DOMAIN ') if m in line),None)
                if not marker:continue
                payload=line.split(marker,1)[1]
                try:
                    if len(payload.encode())>128*1024:raise ValueError('oversize trace')
                    e,_=json.JSONDecoder().raw_decode(payload)
                    if not isinstance(e,dict):raise ValueError('object required')
                    if e.get('namespace')!='ai-workflows':continue
                    if not isinstance(e.get('runID'),str) or not e['runID'].startswith('ui-'):continue
                    if not all(isinstance(e.get(k),str) and 0<len(e[k])<=253 for k in ('podUID','pod','timestamp')):
                        raise ValueError('identity absent')
                    if not decision_trace._validate(e,e['runID'],e['podUID']):raise ValueError('invalid trace')
                    if marker=='KAI_DECISION_TRACE ':
                        if not decision_trace._attempt(e):raise ValueError('invalid decision')
                    elif not (type(e.get('sequence')) is int and isinstance(e.get('input'),list) and isinstance(e.get('output'),list)):
                        raise ValueError('invalid domain')
                    body=marker+json.dumps(e,sort_keys=True,allow_nan=False,separators=(',',':'))
                    digest=hashlib.sha256(body.encode()).hexdigest()
                    cur=db.execute('INSERT OR IGNORE INTO events VALUES (?,?,?,?,?,?,?,?,?)',
                        (digest,e['podUID'],e['namespace'],e['pod'],e['runID'],e['timestamp'],body,json.dumps(source),now()))
                    added+=cur.rowcount
                except (ValueError,TypeError,KeyError):invalid+=1
        if invalid:self.issue('invalid_trace',now(),now(),str(invalid)+' malformed/oversized KAI trace records; identities/content unknown')
        return {'added':added,'lastTimestamp':last_timestamp,'invalid':invalid}

    def lookup(self,pod):
        m=pod['metadata'];run=m.get('annotations',{}).get('gpu.platform.io/run-id')
        identity=(m['uid'],m.get('namespace'),m['name'],run)
        with self.connect() as db:
            count=db.execute('SELECT count(*) FROM events WHERE uid=? AND namespace=? AND pod=? AND run_id=?',identity).fetchone()[0]
            rows=db.execute('SELECT body,source,stored_at FROM events WHERE uid=? AND namespace=? AND pod=? AND run_id=? ORDER BY timestamp DESC,rowid DESC LIMIT 500',identity).fetchall()
        # The complete archive is retained; this view is deliberately bounded.
        rows.reverse();events=decision_trace.collect('\n'.join(r[0] for r in rows),run,m['uid'])
        for e in events:
            for body,source,stored_at in reversed(rows):
                if not body.startswith('KAI_DECISION_TRACE '):continue
                original=json.loads(body.split(' ',1)[1])
                if (original.get('session'),original.get('attempt'),original.get('revision'))==(e.get('session'),e.get('attempt'),e.get('revision')):
                    e['logSource']=dict(json.loads(source),archivePath=str(self.path),storedAt=stored_at);break
        health=self.get_meta('health',{})
        info={'path':str(self.path),'storedRecords':count,'displayedAttempts':len(events),
              'viewRecordLimit':500,'attemptDisplayLimit':4,'health':health,
              'historyCompleteness':'unverified; logging before collector start and upstream rotation cannot be reconstructed',
              'issues':self.issues(m['uid'],m.get('creationTimestamp'))}
        if health.get('checkedAt') and age(health['checkedAt'])>60:
            info['issues'].append({'code':'collector_stale','from':health['checkedAt'],'to':now(),
                                   'detail':'No collector heartbeat for over 60 seconds; later trace coverage unknown','uid':None})
        return events,info

    def save_snapshot(self,value):
        m=value['pod']['metadata'];uid=m['uid']
        # Only sanitized evidence generated by decision_cli.collect is accepted.
        for c in value['pod'].get('spec',{}).get('containers',[])+value['pod'].get('spec',{}).get('initContainers',[]):
            if set(c)-{'name','resources'}:raise ValueError('Unsanitized Pod cannot be archived')
        import pool_decision
        observed=pool_decision.project(value['pod'],[],value['claims'],value['slices'],value.get('cudaLog',''))
        execution=None
        if (observed['pod']['node'] and observed['allocation']['state']=='allocated' and
            observed['allocation']['devices'] and all(d['identityState']=='observed' for d in observed['allocation']['devices'])):
            execution={k:observed[k] for k in ('pod','allocation','cuda')}
            execution['observedAt']=value['observedAt']
            execution['meaning']='Historical allocation observed before release; not current ownership'
        with self.connect() as db:
            old=db.execute('SELECT body FROM observations WHERE uid=?',(uid,)).fetchone()
            if old and json.loads(old[0])['observedAt']>value['observedAt']:raise ValueError('Observation time moved backwards')
            if execution:
                key='execution:'+uid
                saved=db.execute('SELECT body FROM metadata WHERE name=?',(key,)).fetchone()
                prior=json.loads(saved[0]) if saved else None
                # Preserve proven CUDA identity across later empty/unavailable API/log observations.
                if not prior or prior['cuda']['match']!='match' or execution['cuda']['match']=='match':
                    db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',(key,json.dumps(execution,ensure_ascii=False,allow_nan=False)))
            db.execute('INSERT OR REPLACE INTO observations VALUES (?,?)',(uid,json.dumps(value,ensure_ascii=False,allow_nan=False)))

    def snapshot(self,uid):
        with self.connect() as db:
            row=db.execute('SELECT body FROM observations WHERE uid=?',(uid,)).fetchone()
            identity=db.execute('SELECT namespace,pod,run_id,stored_at FROM events WHERE uid=? ORDER BY rowid DESC LIMIT 1',(uid,)).fetchone()
        if row:value=json.loads(row[0])
        elif identity:
            # Recover only identity stated by KAI; do not turn selectedNode into an actual Pod binding.
            ns,name,run,stored_at=identity
            value={'schema':1,'kind':'GpuSchedulingDecisionEvidence','observedAt':stored_at,
                'pod':{'metadata':{'uid':uid,'namespace':ns,'name':name,'annotations':{'gpu.platform.io/run-id':run}},
                       'spec':{},'status':{}},'claims':[],'slices':[],'cudaLog':'','source':{'archiveOnly':True}}
        else:raise ValueError('No saved trace or API observation for this Pod UID')
        events,info=self.lookup(value['pod'])
        value['attempts']=events;value['source']['archive']=info
        execution=self.get_meta('execution:'+uid)
        if execution:value['executionEvidence']=execution
        return value

    def summary(self):
        with self.connect() as db:
            rows=db.execute('SELECT uid,namespace,pod,count(*),max(timestamp) FROM events GROUP BY uid,namespace,pod ORDER BY max(timestamp) DESC LIMIT 100').fetchall()
        return {'path':str(self.path),'health':self.get_meta('health',{}),
                'jobs':[dict(zip(('uid','namespace','pod','records','latestTraceAt'),r)) for r in rows],
                'issues':self.issues()}
