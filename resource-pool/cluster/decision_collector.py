#!/usr/bin/env python3
"""Read KAI logs incrementally and persist per-Pod decisions on the operator host."""
import argparse
import datetime as dt
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

sys.dont_write_bytecode=True
from decision_archive import Archive,DEFAULT_DB,now,age,parse_time
from decision_cli import Client,collect

LOG_LIMIT=4*1024*1024


class CollectorClient(Client):
    def logs_since(self,name,namespace,container,since):
        args=['logs',name,'-n',namespace,'-c',container,'--timestamps=true','--limit-bytes='+str(LOG_LIMIT)]
        args+=['--since-time='+since] if since else ['--since=900s']
        # No --tail: resume by durable timestamp instead of repeatedly losing the first decision.
        return self._read(args,raw=True)


def scheduler(client):
    listing=client.get('pods',namespace='kai-scheduler',selector='app=kai-scheduler-default')
    items=[p for p in listing['items'] if p.get('status',{}).get('phase')=='Running' and
           any(c.get('name')=='kai-scheduler-default' for c in p.get('spec',{}).get('containers',[]))]
    if len(items)!=1:raise ValueError('Expected exactly one running KAI scheduler')
    p=items[0]
    return {'schedulerPod':p['metadata']['name'],'schedulerPodUID':p['metadata']['uid'],
            'schedulerRestarts':[c.get('restartCount',0) for c in p.get('status',{}).get('containerStatuses',[]) if c['name']=='kai-scheduler-default'],
            'schedulerImages':[c.get('image') for c in p['spec']['containers'] if c['name']=='kai-scheduler-default']}


def same_container(a,b):
    return all(a.get(k)==b.get(k) for k in ('schedulerPodUID','schedulerRestarts'))


def resume_time(cursor):
    # One-second overlap preserves records with identical timestamps; SQLite removes duplicates.
    t=parse_time(cursor)-dt.timedelta(seconds=1)
    return t.isoformat().replace('+00:00','Z')


def poll(client,archive):
    start=now();old=archive.get_meta('cursor',{});health=archive.get_meta('health',{})
    try:
        source=scheduler(client)
        if old and not same_container(source,old):
            archive.issue('scheduler_changed',old['checkedAt'],start,
                          'Scheduler Pod/restart changed; old container tail may be missing, exact events unknown')
        if health.get('checkedAt') and age(health['checkedAt'])>30:
            archive.issue('collector_pause',health['checkedAt'],start,
                          'Collector paused; replay attempted from saved cursor, upstream rotation coverage unverified')
        since=resume_time(old['timestamp']) if old.get('timestamp') and same_container(source,old) else None
        raw=client.logs_since(source['schedulerPod'],'kai-scheduler','kai-scheduler-default',since)
        if not same_container(source,scheduler(client)):raise ValueError('Scheduler changed during log fetch')
        result=archive.ingest(raw,source)
        if len(raw.encode())>=LOG_LIMIT-4096:
            archive.issue('fetch_limit',old.get('checkedAt',start),now(),
                          '4 MiB read limit reached; resume at last complete line; later records pending, missing count unknown')
        if raw and not result['lastTimestamp']:
            archive.issue('timestamp_missing',start,now(),'No complete timestamped log line; cursor not advanced')
        timestamp=result['lastTimestamp'] or (old.get('timestamp') if same_container(source,old) else None)
        archive.set_meta('cursor',dict(source,timestamp=timestamp,checkedAt=now()))
        if not archive.get_meta('startedAt'):archive.set_meta('startedAt',start)
        archive.set_meta('health',{'state':'running','checkedAt':now(),'source':source,
             'startedAt':archive.get_meta('startedAt'),'lastAddedRecords':result['added'],
             'historyBeforeStart':'not verified','pollSeconds':5})
    except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
        archive.issue('log_fetch_failed',old.get('checkedAt',start),now(),
                      'KAI log read failed ('+type(exc).__name__+'); affected candidates/scores/filters cannot be counted')
        archive.set_meta('health',{'state':'error','checkedAt':now(),'reason':str(exc)[:400]})
        return
    # Save sanitized API/CUDA observations too, so deleted Pods can be inspected later.
    # Only Pods that explicitly opted into trace collection are considered.
    try:pods=client.get('pods',namespace='ai-workflows')['items']
    except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
        archive.issue('pod_list_failed',start,now(),'Pod API read failed; allocation/CUDA snapshots not refreshed');return
    for p in pods:
        m=p['metadata'];annotations=m.get('annotations',{})
        if annotations.get('gpu.platform.io/decision-trace')!='v1' or not annotations.get('gpu.platform.io/run-id','').startswith('ui-'):continue
        if not archive.lookup(p)[0]:continue
        if p.get('status',{}).get('phase') in ('Succeeded','Failed'):
            try:
                old_snapshot=archive.snapshot(m['uid'])
                if old_snapshot['pod'].get('status',{}).get('phase')==p['status']['phase']:continue
            except ValueError:pass
        try:archive.save_snapshot(collect(client,m['name'],m['uid'],archive=archive))
        except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
            archive.issue('snapshot_failed',start,now(),'Pod/Claim/CUDA snapshot unavailable ('+type(exc).__name__+'); saved trace retained',m['uid'])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',default=str(DEFAULT_DB));parser.add_argument('--once',action='store_true')
    args=parser.parse_args(argv)
    import fcntl # Collector runs on the Linux operator host; tests exercise poll on Windows.
    path=Path(args.db);path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    with path.with_suffix('.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Another collector owns this archive; no duplicate started')
        archive=Archive(path)
        try:
            while True:
                size=sum(p.stat().st_size for p in path.parent.glob(path.name+'*') if p.is_file())
                if size>256*1024*1024:
                    archive.set_meta('health',{'state':'storage_limit','checkedAt':now(),'reason':'256 MiB budget reached; archive retained, collection stopped'})
                    raise SystemExit('Archive storage budget reached; no data deleted. Operator action required.')
                poll(CollectorClient(),archive)
                if args.once:print(json.dumps(archive.summary(),ensure_ascii=False));return 0
                time.sleep(5)
        except KeyboardInterrupt:return 0


if __name__=='__main__':sys.exit(main())
