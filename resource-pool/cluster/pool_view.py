#!/usr/bin/env python3
"""Read-only GpuResourcePool console entry point."""
import argparse
import datetime as dt
import json
import math
import subprocess
import sys
import time

import pool_console


def utc_now():
    return dt.datetime.now(dt.timezone.utc)


def get_object():
    args = ['kubectl', '--kubeconfig=' + pool_console.KUBECONFIG, '--request-timeout=10s',
            'get', 'gpuresourcepool', 'gpu-pool', '-o', 'json']
    response = subprocess.run(args, text=True, capture_output=True, timeout=15, check=True)
    return json.loads(response.stdout)


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _timestamp(value):
    _require(isinstance(value, str), 'Missing observation timestamp')
    value = dt.datetime.fromisoformat(value.replace('Z', '+00:00'))
    _require(value.tzinfo is not None and value.utcoffset() is not None, 'Timestamp timezone is missing')
    return value


def _integer(value):
    return type(value) is int and value >= 0


def _strings(value):
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def project_object(obj, now=None):
    """Reject stale or incomplete CRD observations before returning any counts."""
    try:
        return _project_object(obj, now if now is not None else utc_now())
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError('Incomplete GpuResourcePool observation') from exc


def _project_object(obj, now):
    _require(obj['kind'] == 'GpuResourcePool' and obj['metadata']['name'] == 'gpu-pool',
             'Unexpected GpuResourcePool identity')
    status = obj['status']
    _require(status['phase'] in ('Observed', 'Partial'), 'GpuResourcePool observation is unavailable')
    generation = obj['metadata']['generation']
    _require(_integer(generation) and type(status['observedGeneration']) is int and
             status['observedGeneration'] == generation, 'GpuResourcePool generation is not observed')
    observed = _timestamp(status['observedAt'])
    valid_until = _timestamp(status['validUntil'])
    _require(0 <= (now - observed).total_seconds() <= 60 and valid_until > now,
             'GpuResourcePool observation is stale, expired or in the future')
    started = status.get('collectionStartedAt')
    if started is not None:
        _require(_timestamp(started) <= observed, 'Collection starts after observation')
    ref = obj['spec']['nodePoolRef']
    _require(all(isinstance(ref[k], str) and ref[k] for k in ('name', 'uid')),
             'NodePool reference identity is missing')
    summary = status['summary']
    keys = ('units', 'assigned', 'unassigned', 'unknown')
    _require(all(_integer(summary[k]) for k in keys), 'Invalid inventory summary counts')
    rows = status['resources']
    _require(isinstance(rows, list) and len(rows) <= 4096, 'Invalid inventory row count')
    totals = dict.fromkeys(keys, 0)
    identities, uuids, nodes = set(), set(), set()
    for row in rows:
        _require(all(isinstance(row[k], str) for k in ('node', 'model', 'path', 'resource', 'capacity', 'note')),
                 'Invalid inventory text fields')
        _require(row['node'] and row['resource'] and row['path'] in ('native', 'DRA'),
                 'Missing inventory resource identity')
        identity = (row['node'], row['path'], row['resource'])
        _require(identity not in identities, 'Duplicate inventory row')
        identities.add(identity); nodes.add(row['node'])
        if row['path'] == 'DRA':
            _require(isinstance(row['uuid'], str) and row['uuid'] and row['uuid'] not in uuids,
                     'Missing or duplicate DRA UUID')
            uuids.add(row['uuid'])
        else:
            _require(row['uuid'] is None, 'Native slot row cannot claim a device UUID')
        units, assigned, unassigned = row['units'], row['assigned'], row['unassigned']
        _require(_integer(units), 'Invalid advertised units')
        totals['units'] += units
        if assigned is None:
            _require(unassigned is None, 'Unknown assignment cannot claim unassigned units')
            totals['unknown'] += units
        else:
            _require(_integer(assigned) and _integer(unassigned) and assigned + unassigned == units,
                     'Inconsistent row assignment counts')
            totals['assigned'] += assigned
            totals['unassigned'] += unassigned
        _require(_strings(row['owner']) and _strings(row['nodeFlags']), 'Invalid inventory owner or flags')
        for field in ('usedGiB', 'freeGiB'):
            value = row[field]
            _require(value is None or (type(value) in (int, float) and math.isfinite(value) and value >= 0),
                     'Invalid measured memory')
    _require(all(summary[k] == totals[k] for k in keys), 'Summary differs from complete inventory rows')
    _require(_integer(status['nodeCount']) and status['nodeCount'] > 0 and
             _integer(status['gpuNodeCount']) and status['gpuNodeCount'] == len(nodes) <= status['nodeCount'],
             'Node counts differ from inventory rows')
    _require(_strings(status['warnings']) and isinstance(status['sourceVersions'], dict) and
             all(isinstance(k, str) and isinstance(v, str) for k, v in status['sourceVersions'].items()),
             'Invalid observation provenance')
    warnings = list(status['warnings'])
    reservation_state = status.get('reservationState')
    reservations = None
    if reservation_state == 'Observed':
        reservations = status['reservations']
        _require(isinstance(reservations, list) and len(reservations) <= 200 and
                 all(isinstance(record, dict) for record in reservations), 'Incomplete reservation observation')
    else:
        warnings.append('Reservation state is not Observed; reservation phases are not shown.')
    return {'pool': ref['name'], 'poolUid': ref['uid'], 'nodeCount': status['nodeCount'],
            'gpuNodeCount': status['gpuNodeCount'], 'observedAt': status['observedAt'],
            'validUntil': status['validUntil'], 'collectionStartedAt': started,
            'sourceVersions': status['sourceVersions'], 'summary': summary, 'rows': rows,
            'warnings': warnings, 'reservationState': reservation_state, 'reservations': reservations}


def format_observation(result, as_json=False):
    if as_json:
        return json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return pool_console.render(result, reservations=result['reservations'])


def main():
    if sys.argv[1:2] == ['decision']:
        import decision_cli
        return decision_cli.main(sys.argv[2:])
    if sys.argv[1:2] != ['resources']:
        return pool_console.main()
    parser = argparse.ArgumentParser(prog=sys.argv[0] + ' resources',
        description='Read current GpuResourcePool status; Free(API) is not a placement guarantee.')
    parser.add_argument('--watch', action='store_true', help='refresh every 5 seconds; stop on invalid observation')
    parser.add_argument('--json', action='store_true', help='validated observation as JSON; one object per refresh')
    args = parser.parse_args(sys.argv[2:])
    try:
        while True:
            if args.watch and not args.json:
                print('\x1b[2J\x1b[H', end='', flush=True)
            result = project_object(get_object())
            print(format_observation(result, as_json=args.json), flush=True)
            if not args.watch:
                return 0
            time.sleep(5)
    except KeyboardInterrupt:
        return 0
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print('Observation failed (no FREE inference): ' + str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
