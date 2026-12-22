"""Pure read-only projection of observed KAI decisions and Pod device allocation.

No scheduling formula is evaluated here. A scheduler submission, a Pod binding,
a Claim allocation and a container CUDA observation remain separate evidence.
"""
import copy
import json
import math
import unicodedata
import uuid


RUN = 'gpu.platform.io/run-id'
MAX_CUDA_LOG = 1024 * 1024


def _text(value):
    return isinstance(value, str) and bool(value)


def _safe(value, warnings):
    """Escape terminal controls without dropping source text or rounding numbers."""
    if isinstance(value, str):
        return ''.join(('\\u%04x' % ord(c)) if unicodedata.category(c) in
                       ('Cc', 'Cf', 'Cs', 'Zl', 'Zp') else c for c in value)
    if type(value) is float and not math.isfinite(value):
        warnings.append('Non-finite source value was replaced with unknown.')
        return None
    if value is None or type(value) in (bool, int, float):
        return value
    if isinstance(value, list):
        return [_safe(item, warnings) for item in value]
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError('Observation object keys must be strings')
        return {_safe(key, warnings): _safe(item, warnings) for key, item in value.items()}
    raise ValueError('Observation is not JSON data')


def _identity_matches(event, identity):
    return (isinstance(event, dict) and event.get('pod') == identity['name'] and
            event.get('namespace') == identity['namespace'] and event.get('podUID') == identity['uid'] and
            identity['runID'] is not None and event.get('runID') == identity['runID'])


def _attempts(events, identity, warnings):
    result = []
    for original in events:
        if not _identity_matches(original, identity):
            warnings.append('Ignored decision record with mismatched Pod name, namespace, UID or run ID.')
            continue
        event = copy.deepcopy(original)
        domains = []
        for domain in event.get('domains', []):
            if _identity_matches(domain, identity) and domain.get('session') == event.get('session'):
                domains.append(domain)
            else:
                warnings.append('Ignored domain record with mismatched Pod or scheduler session identity.')
        if 'domains' in event:
            event['domains'] = domains
        event['nodeMatch'] = 'unknown'
        if event.get('outcome') == 'bind_submitted' and identity['node'] and _text(event.get('selectedNode')):
            event['nodeMatch'] = 'match' if event['selectedNode'] == identity['node'] else 'mismatch'
            if event['nodeMatch'] == 'mismatch':
                warnings.append('KAI bind_submitted node differs from the observed Pod node.')
        result.append(event)
    return result


def _claim_references(pod, warnings):
    direct = pod.get('spec', {}).get('resourceClaims', [])
    statuses = pod.get('status', {}).get('resourceClaimStatuses', [])
    if not isinstance(direct, list) or not isinstance(statuses, list):
        warnings.append('Pod Claim references are malformed.')
        return True, [], True
    values, aliases, bad = {}, set(), False
    for item in direct + statuses:
        if not isinstance(item, dict) or not _text(item.get('name')):
            bad = True
            continue
        alias, name = item['name'], item.get('resourceClaimName')
        aliases.add(alias)
        if name is None:
            continue
        if not _text(name):
            bad = True
            continue
        if alias in values and values[alias] != name:
            bad = True
        values[alias] = name
    if bad:
        warnings.append('Conflicting or malformed Pod Claim reference maps; allocation identity is unknown.')
        return True, [], True
    unresolved = aliases - set(values)
    if unresolved:
        warnings.append('Pod Claim template mapping is not observed for: ' + ', '.join(sorted(unresolved)))
    return bool(direct or statuses), sorted(set(values.values())), bool(unresolved)


def _claim_owner(claim, identity):
    refs = claim.get('status', {}).get('reservedFor', [])
    owners = claim.get('metadata', {}).get('ownerReferences', [])
    if not isinstance(refs, list) or not isinstance(owners, list):
        return False
    reserved = any(isinstance(ref, dict) and ref.get('uid') == identity['uid'] and
                   ref.get('resource', 'pods') == 'pods' and ref.get('apiGroup', '') == '' and
                   ref.get('name', identity['name']) == identity['name'] for ref in refs)
    pod_owners = [ref for ref in owners if isinstance(ref, dict) and
                  ref.get('kind') == 'Pod' and ref.get('controller') is True]
    owned = any(ref.get('uid') == identity['uid'] and ref.get('name', identity['name']) == identity['name']
                for ref in pod_owners)
    contradictory_owner = any(ref.get('uid') != identity['uid'] or
                              ref.get('name', identity['name']) != identity['name'] for ref in pod_owners)
    # A template's Pod owner is useful before reservedFor appears, but cannot
    # override an explicitly observed reservation exclusively for another UID.
    return not contradictory_owner and (reserved or (owned and not refs))


def _attribute(device, name):
    attrs = device.get('attributes', {})
    if not isinstance(attrs, dict):
        raise ValueError('ResourceSlice attributes are malformed')
    short, qualified = attrs.get(name), attrs.get('gpu.nvidia.com/' + name)
    if short is not None and qualified is not None and short != qualified:
        raise ValueError('Conflicting ResourceSlice attributes')
    value = short if short is not None else qualified
    if value is None:
        return None
    if not isinstance(value, dict) or not _text(value.get('string')):
        raise ValueError('ResourceSlice string attribute is malformed')
    return value['string']


def _pool_devices(slices, driver, pool):
    items = [item for item in slices if isinstance(item, dict) and
             item.get('spec', {}).get('driver') == driver and
             item.get('spec', {}).get('pool', {}).get('name') == pool]
    if not items:
        raise ValueError('matching ResourceSlice pool is not observed')
    if any(type(item['spec']['pool'].get('generation')) is not int or
           item['spec']['pool']['generation'] < 0 for item in items):
        raise ValueError('ResourceSlice pool generation is invalid')
    generation = max(item['spec']['pool']['generation'] for item in items)
    current = [item for item in items if item['spec']['pool']['generation'] == generation]
    names = [item.get('metadata', {}).get('name') for item in current]
    if not all(_text(name) for name in names) or len(set(names)) != len(names):
        raise ValueError('ResourceSlice identities are missing or duplicated')
    if any(type(item['spec']['pool'].get('resourceSliceCount')) is not int or
           item['spec']['pool']['resourceSliceCount'] != len(current) for item in current):
        raise ValueError('highest ResourceSlice generation is incomplete')
    result, uuids = {}, set()
    for item in current:
        spec = item['spec']
        if not _text(spec.get('nodeName')) or spec.get('allNodes') or spec.get('nodeSelector'):
            raise ValueError('ResourceSlice node identity is unknown or shared')
        if not isinstance(spec.get('devices'), list):
            raise ValueError('ResourceSlice device list is missing')
        for device in spec['devices']:
            if not isinstance(device, dict) or not _text(device.get('name')) or device['name'] in result:
                raise ValueError('ResourceSlice device identity is missing or duplicated')
            device_uuid = _attribute(device, 'uuid')
            if device_uuid and device_uuid in uuids:
                raise ValueError('ResourceSlice UUID is duplicated')
            if device_uuid:
                uuids.add(device_uuid)
            result[device['name']] = (device, spec['nodeName'])
    return result, generation


def _selector_conflict(selector, node):
    """Only evaluate explicit metadata.name fields; never infer a node from affinity."""
    if not selector or not node:
        return False
    terms = selector.get('nodeSelectorTerms') if isinstance(selector, dict) else None
    if not isinstance(terms, list) or not terms:
        return True
    for term in terms:
        if not isinstance(term, dict):
            return True
        fields = term.get('matchFields', [])
        if not isinstance(fields, list):
            return True
        rejected = False
        for field in fields:
            if not isinstance(field, dict):
                return True
            if field.get('key') != 'metadata.name':
                continue
            values = field.get('values', [])
            if not isinstance(values, list) or any(not _text(value) for value in values):
                return True
            if field.get('operator') == 'In' and node not in values:
                rejected = True
            elif field.get('operator') == 'NotIn' and node in values:
                rejected = True
        if not rejected:
            return False
    return True


def _resolve_device(raw, claim, slices, identity, warnings):
    meta = claim['metadata']
    row = dict.fromkeys(('request', 'driver', 'pool', 'device', 'uuid', 'type',
                         'parentUUID', 'profile', 'memory', 'node', 'poolGeneration'))
    row.update(claim=meta['name'], claimUID=meta['uid'], identityState='unknown')
    if not isinstance(raw, dict):
        warnings.append('Claim allocation result is malformed.')
        return row
    for key in ('request', 'driver', 'pool', 'device'):
        row[key] = raw.get(key)
    try:
        if not all(_text(row[key]) for key in ('driver', 'pool', 'device')):
            raise ValueError('Claim allocation driver/pool/device is missing')
        devices, generation = _pool_devices(slices, row['driver'], row['pool'])
        if row['device'] not in devices:
            raise ValueError('allocated device is not present in the current ResourceSlice pool')
        device, node = devices[row['device']]
        if identity['node'] and node != identity['node']:
            raise ValueError('ResourceSlice node differs from the actual Pod node')
        allocation = claim.get('status', {}).get('allocation', {})
        if _selector_conflict(allocation.get('nodeSelector'), node):
            raise ValueError('Claim node affinity conflicts with the ResourceSlice node')
        kind, device_uuid = _attribute(device, 'type'), _attribute(device, 'uuid')
        if kind not in ('gpu', 'mig') or not device_uuid:
            raise ValueError('ResourceSlice GPU/MIG type or UUID is missing')
        parent = _attribute(device, 'parentUUID')
        if kind == 'mig' and not parent:
            raise ValueError('MIG parent UUID is missing')
        capacity = device.get('capacity', {}).get('memory', {})
        if not isinstance(capacity, dict):
            raise ValueError('ResourceSlice advertised memory is malformed')
        row.update(uuid=device_uuid, type=kind, parentUUID=parent,
                   profile=_attribute(device, 'profile'), memory=capacity.get('value'),
                   node=node, poolGeneration=generation, identityState='observed')
    except ValueError as exc:
        warnings.append('Claim ' + meta['name'] + ': ' + str(exc) + '; device identity remains unknown.')
    return row


def _allocation(pod, claims, slices, identity, warnings):
    has_refs, names, incomplete = _claim_references(pod, warnings)
    result = {'state': 'native' if not has_refs else 'unknown', 'claims': [], 'devices': []}
    for name in names:
        candidates = [c for c in claims if isinstance(c, dict) and
                      c.get('metadata', {}).get('name') == name and
                      c.get('metadata', {}).get('namespace') == identity['namespace']]
        entry = {'name': name, 'uid': None, 'state': 'unknown', 'reason': None}
        result['claims'].append(entry)
        if len(candidates) != 1:
            entry['reason'] = 'Claim is missing or its namespace/name identity is duplicated'
        else:
            claim = candidates[0]
            entry['uid'] = claim['metadata'].get('uid')
            if not _text(entry['uid']) or not _claim_owner(claim, identity):
                entry['reason'] = 'Claim reservation or controller ownership does not establish this Pod UID'
            else:
                allocated = claim.get('status', {}).get('allocation', {}).get('devices', {}).get('results')
                if not isinstance(allocated, list) or not allocated:
                    entry['reason'] = 'Claim device allocation is not observed'
                else:
                    entry['state'] = 'allocated'
                    result['devices'].extend(_resolve_device(d, claim, slices, identity, warnings) for d in allocated)
        if entry['reason']:
            incomplete = True
            warnings.append('Claim ' + name + ': ' + entry['reason'] + '.')
    if result['devices']:
        result['state'] = 'partial' if incomplete or any(d['identityState'] != 'observed'
                                                       for d in result['devices']) else 'allocated'
    return result


def _normal_uuid(value):
    if not _text(value):
        return None
    if value.startswith(('GPU-', 'MIG-')):
        value = value[4:]
    try:
        return str(uuid.UUID(value))
    except (ValueError, AttributeError):
        return None


def _cuda(log, identity, allocation, warnings):
    result = {'state': 'unknown', 'observations': [], 'match': 'unknown',
              'reason': 'CUDA UUID observation for this Pod UID is not available'}
    if not isinstance(log, str) or len(log.encode('utf-8')) > MAX_CUDA_LOG:
        warnings.append('CUDA log exceeds the supported bound or is malformed; UUID comparison is unknown.')
        return result
    for line in log.splitlines():
        if len(line.encode('utf-8')) > 65536:
            warnings.append('Oversized CUDA log record ignored.')
            continue
        try:
            event = json.loads(line)
        except (ValueError, TypeError):
            continue
        if (not isinstance(event, dict) or event.get('event') != 'cuda-pass' or
                event.get('podUid') != identity['uid'] or not _normal_uuid(event.get('uuid'))):
            continue
        if ((event.get('node') is not None and not _text(event['node'])) or
                (event.get('uuidSource') is not None and not _text(event['uuidSource']))):
            warnings.append('Malformed CUDA node or UUID source ignored; comparison is unknown.')
            continue
        result['observations'].append({key: event.get(key) for key in
            ('podUid', 'node', 'uuid', 'uuidSource', 'torchUuid', 'bufferBytes', 'sum')})
    events = result['observations']
    if not events:
        return result
    result['state'] = 'observed'
    if len({(_normal_uuid(e['uuid']), e['node'], e['uuidSource']) for e in events}) != 1:
        result.update(state='conflict', reason='Conflicting CUDA UUID observations for this Pod UID')
        warnings.append(result['reason'])
        return result
    devices = allocation['devices']
    if allocation['state'] != 'allocated' or len(devices) != 1:
        result['reason'] = 'A single fully observed Claim device is required by the single-device CUDA probe'
        return result
    event, device = events[-1], devices[0]
    if device['type'] == 'mig' and event['uuidSource'] != 'cuDeviceGetUuid_v2':
        result['reason'] = 'MIG UUID comparison requires cuDeviceGetUuid_v2; a parent UUID cannot identify a child'
        return result
    expected = _normal_uuid(device['uuid'])
    if not expected:
        result['reason'] = 'Claim UUID representation is not supported for exact comparison'
        return result
    if not identity['node'] or not _text(event['node']):
        result['reason'] = 'Actual Pod node or CUDA observation node is unknown'
        return result
    match = event['node'] == identity['node'] and _normal_uuid(event['uuid']) == expected
    result.update(match='match' if match else 'mismatch',
                  reason='Exact observed Claim UUID and CUDA UUID/node comparison')
    return result


def collection_gaps(events, source, allocation, cuda):
    """Identify missing fields; never infer lost node names or an expected plugin list."""
    missing=[]
    def add(code,scope,detail,count=None):
        row={'code':code,'scope':scope,'detail':detail}
        if count is not None:row['count']=count
        if row not in missing:missing.append(row)
    for e in events:
        scope='session=%s attempt=%s revision=%s'%(e.get('session'),e.get('attempt'),e.get('revision'))
        nodes=e.get('nodes',[]);expected=e.get('candidateCount')
        if type(expected) is int and expected>len(nodes):
            add('candidate_records_missing',scope,'후보 기록 %d/%d개: %d개 누락, 누락 노드 이름은 기록에 없음'%(len(nodes),expected,expected-len(nodes)),expected-len(nodes))
        for n in nodes:
            if n.get('total') is None:add('total_missing',scope,'노드 '+str(n.get('node'))+'의 총점 미수집')
            for score in n.get('scores',[]):
                if score.get('value') is None:add('score_missing',scope,'노드 '+str(n.get('node'))+' / '+str(score.get('callback'))+' 점수 미수집')
        if e.get('truncated') or any(d.get('truncated') for d in e.get('domains',[])):
            add('record_truncated',scope,'KAI record truncated: 후보/점수/토폴로지 중 생략된 상세 항목은 기록된 수치 외에는 확인 불가')
        if e.get('logSource',{}).get('logPossiblyTruncated'):
            add('history_unknown',scope,'Saved source may be truncated: 이 시도 이전/이후 로그 범위 제한. 누락 시도 수·내용 확인 불가; 표시된 점수 누락을 뜻하지 않음')
    if not events:add('decision_missing','KAI','이 Pod UID와 일치하는 KAI 판단 기록 없음: 후보·점수·필터 결과 미수집')
    if source.get('archiveOnly'):
        add('api_snapshot_missing','Pod/Claim/CUDA','KAI 판단은 저장됐으나 API 관측은 없음. 실제 배치 노드·장치·CUDA는 미수집')
    if source.get('logPossiblyTruncated'):
        add('history_unknown','current fetch','Log window may be truncated: 최근 %ss / %s행 / %s바이트 범위. 범위 밖 판단의 누락 수·내용 확인 불가'%(source.get('logWindowSeconds',900),source.get('logTailLines',1000),source.get('logLimitBytes',1048576)))
    for issue in source.get('archive',{}).get('issues',[]):
        add('archive_'+issue['code'],str(issue.get('from'))+' ~ '+str(issue.get('to')),issue['detail'])
    if allocation.get('state')=='unknown':
        for c in allocation.get('claims',[]):
            if c.get('state')=='unknown':add('claim_missing',str(c.get('name')),str(c.get('reason')))
    if cuda.get('state')=='unknown':add('cuda_missing','CUDA',str(cuda.get('reason'))+'; 실행 전일 수 있으며 실패로 단정하지 않음')
    return missing


def project(pod, attempts, claims, slices, cuda_log='', source=None):
    """Return schema 1 evidence; missing observations never imply zero or release.

    ``attempts`` are schema-1 records validated by decision_trace.collect. This
    boundary additionally checks the complete current Pod identity and escapes
    terminal controls in every retained source value.
    """
    if not isinstance(pod, dict) or not isinstance(pod.get('metadata'), dict):
        raise ValueError('Pod identity is missing')
    meta = pod['metadata']
    if not all(_text(meta.get(key)) for key in ('name', 'namespace', 'uid')):
        raise ValueError('Pod name, namespace and UID are required')
    if not all(isinstance(values, list) for values in (attempts, claims, slices)):
        raise ValueError('Attempts, Claims and ResourceSlices must be lists')
    if len(attempts) > 64 or len(claims) > 4096 or len(slices) > 4096:
        raise ValueError('Observation collection exceeds the supported bound')
    warnings = []
    annotation = meta.get('annotations', {}).get(RUN)
    # KAI records the annotation. The same-named label is reservation/workload
    # ownership metadata and deliberately differs on console reservations.
    run = annotation if _text(annotation) else None
    identity = {'name': meta['name'], 'namespace': meta['namespace'], 'uid': meta['uid'],
                'node': pod.get('spec', {}).get('nodeName') or None,
                'phase': pod.get('status', {}).get('phase') or None, 'runID': run}
    events = _attempts(attempts, identity, warnings)
    # collect emits observed attempts in timestamp order. Preserve that order,
    # including session identities and revisions, rather than ranking policies.
    latest = events[-1] if events else None
    allocation = _allocation(pod, claims, slices, identity, warnings)
    if isinstance(source,dict) and source.get('archiveOnly'):
        allocation={'state':'unknown','claims':[],'devices':[]}
    observation = _cuda(cuda_log, identity, allocation, warnings)
    missing=collection_gaps(events,source or {},allocation,observation)
    warnings.extend(item['scope']+': '+item['detail'] for item in missing
                    if item['code'] not in ('cuda_missing','claim_missing'))
    result = {'schema': 1, 'pod': identity, 'attempts': events, 'latestAttempt': latest,
              'allocation': allocation, 'cuda': observation, 'source': source or {},'missing':missing}
    result = _safe(result, warnings)
    result['warnings'] = list(dict.fromkeys(_safe(warnings, [])))
    return result


def _display(value):
    if value is None:
        return 'unknown'
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return str(value)


def render(report):
    """Readable console evidence with every observed callback and predicate."""
    report = _safe(report, [])
    p, latest = report['pod'], report['latestAttempt']
    lines = ['Pod {namespace}/{name} uid={uid}'.format(**p),
             'Actual Pod node=' + _display(p['node']) + ' phase=' + _display(p['phase']) +
             ' runID=' + _display(p['runID']),
             'KAI attempts observed=' + str(len(report['attempts']))]
    archive=report.get('source',{}).get('archive')
    if archive:
        lines.append('Automatic archive: %s records saved / %s attempts displayed; %s'%(archive['storedRecords'],archive['displayedAttempts'],archive['path']))
        lines.append('History coverage: '+archive['historyCompleteness'])
    for item in report.get('missing',[]):
        lines.append('Data status [%s] %s: %s'%(item['code'],item['scope'],item['detail']))
    source=report.get('source',{})
    lines.insert(0, ('SAVED OBSERVATION (not current state)' if source.get('replay') else 'LIVE OBSERVATION')+
                 ' at='+_display(source.get('observedAt')))
    if latest is not None:
        lines.extend(['', 'NODE                        RANK  TOTAL       FILTER          SELECTED'])
        for node in sorted(latest.get('nodes',[]),key=lambda n:(n.get('rank') or 9999,n.get('node',''))):
            lines.append('{:<27} {:>4}  {:<11} {:<15} {}'.format(
                _display(node.get('node')), _display(node.get('rank')),
                _display(node.get('total')), _display(node.get('fit')),
                'yes' if node.get('node')==latest.get('selectedNode') else '-'))
            if node.get('reason'):lines.append('  reason: '+_display(node['reason']))
        lines.append('Selected in recorded attempt; actual Pod node='+_display(p['node'])+
                     '; nodeMatch='+latest['nodeMatch'])
    for device in report['allocation']['devices']:
        lines.append('GPU/MIG: '+_display(device.get('uuid'))+' | '+_display(device.get('profile'))+
                     ' | '+_display(device.get('memory'))+' | Claim='+_display(device.get('claim')))
    lines.append('CUDA / allocation UUID: '+report['cuda']['match'])
    execution=report.get('executionEvidence')
    if execution:
        lines.append('SAVED EXECUTION at='+_display(execution['observedAt'])+' (historical, not current ownership)')
        lines.append('  node='+_display(execution['pod']['node'])+' CUDA / allocation UUID: '+execution['cuda']['match'])
        for device in execution['allocation']['devices']:
            lines.append('  GPU/MIG: '+_display(device.get('uuid'))+' | '+_display(device.get('profile'))+
                         ' | '+_display(device.get('memory'))+' | Claim='+_display(device.get('claim')))
    lines.extend(['', 'Recorded callbacks, filter details and provenance:'])
    for event in report['attempts']:
        lines.append('  session=' + _display(event.get('session')) + ' attempt=' + _display(event.get('attempt')) +
                     ' revision=' + _display(event.get('revision')) + ' stage=' + _display(event.get('stage')) +
                     ' outcome=' + _display(event.get('outcome')) + ' time=' + _display(event.get('timestamp')) +
                     ' selectedNode=' + _display(event.get('selectedNode')) + ' nodeMatch=' + event['nodeMatch'])
        if event.get('reason'):
            lines.append('    reason=' + _display(event['reason']))
        if event.get('logSource'):
            lines.append('    attempt logSource=' + _display(event['logSource']))
    if latest is None:
        lines.append('Latest KAI attempt: unknown (no matching recorded decision)')
    else:
        lines.append('Latest observed KAI node table; candidateCount=' + _display(latest.get('candidateCount')))
        if not latest.get('nodes'):
            lines.append('  No candidate nodes in the observed record')
        for node in latest.get('nodes', []):
            lines.append('  node=' + _display(node.get('node')) + ' rank=' + _display(node.get('rank')) +
                         ' total=' + _display(node.get('total')) + ' filter=' + _display(node.get('fit')))
            for key in ('reason', 'scoreError'):
                if node.get(key):
                    lines.append('    ' + key + '=' + _display(node[key]))
            for score in node.get('scores', []):
                lines.append('    score ' + _display(score))
            for predicate in node.get('predicates', []):
                lines.append('    predicate ' + _display(predicate))
        for domain in latest.get('domains', []):
            lines.append('  domain ' + _display(domain))
        for key in ('inputs', 'topology', 'truncated', 'pipelineOnly'):
            if key in latest:
                lines.append('  ' + key + '=' + _display(latest[key]))
    allocation = report['allocation']
    lines.append('Claim allocation state=' + allocation['state'])
    for claim in allocation['claims']:
        lines.append('  claim ' + _display(claim))
    for device in allocation['devices']:
        lines.append('  device ' + _display(device))
    if allocation['state'] == 'native':
        lines.append('  Native / Device Plugin path: device UUID=unknown')
    lines.append('CUDA state=' + report['cuda']['state'] + ' match=' + report['cuda']['match'] +
                 ' reason=' + report['cuda']['reason'])
    for event in report['cuda']['observations']:
        lines.append('  cuda ' + _display(event))
    if report['source']:
        lines.append('Current fetch source ' + _display(report['source']))
    for warning in report['warnings']:
        lines.append('Warning: ' + warning)
    return '\n'.join(lines)
