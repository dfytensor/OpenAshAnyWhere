# -*- coding: utf-8 -*-
"""ds40_timing.py (temp) - wall / interruption / training hours of DS40 from its log (gaps > 10 min between consecutive records = downtime)."""
import json, datetime
R = '/mnt/e/OpenASH_loom/ufw_ds40/log.jsonl'
recs = []
for l in open(R, encoding='utf-8'):
    l = l.strip()
    if l:
        try:
            recs.append(json.loads(l))
        except ValueError:
            pass
ts = [(r['t'], r) for r in recs if 't' in r]
t0, t1 = ts[0][0], ts[-1][0]
gaps = []
for (a, ra), (b, rb) in zip(ts, ts[1:]):
    if b - a > 600:
        gaps.append((a, b))
down = sum(b - a for a, b in gaps)
fmt = lambda t: datetime.datetime.fromtimestamp(t).strftime('%m-%d %H:%M:%S')
print('first record %s | last record %s | wall %.2f h' % (fmt(t0), fmt(t1), (t1 - t0) / 3600))
print('downtime gaps > 10 min: %d, total %.2f h' % (len(gaps), down / 3600))
for a, b in gaps:
    print('   %s -> %s  (%.2f h)' % (fmt(a), fmt(b), (b - a) / 3600))
print('active time (wall - downtime) %.2f h' % ((t1 - t0 - down) / 3600))
steps = [r for r in recs if 'loss' in r and 'step' in r]
print('loss records %d | first step %s | last step %s' % (len(steps), format(steps[0]['step'], ','), format(steps[-1]['step'], ',')))
res = [r for r in recs if r.get('msg') == 'resumed']
print('resumed records:', [(r['from_step'], fmt(r['t'])) for r in res])
print('sched_origin_recovered:', [(r['sched_origin'], fmt(r['t'])) for r in recs if r.get('msg') == 'sched_origin_recovered'])
rh = [r for r in recs if r.get('msg') == 'resume_hash_recheck']
print('resume saves %d | readback ok %d | mismatched %d | candidates rejected %d' % (
    len(rh), sum(1 for r in rh if r['readback_matches_write']), sum(1 for r in rh if not r['readback_matches_write']),
    sum(1 for r in recs if r.get('msg') == 'resume_candidate_rejected')))
full = [r for r in recs if r.get('full')]
print('full evals %d | first %s | last %s' % (len(full), format(full[0]['step'], ','), format(full[-1]['step'], ',')))
# step time in the three legs
legs = [(832731, 1710000), (1710000, 1760000), (1760000, 1804589)]
for a, b in legs:
    s = [r for r in steps if a < r['step'] <= b]
    if len(s) > 1:
        el = s[-1]['t'] - s[0]['t']; n = s[-1]['step'] - s[0]['step']
        print('   steps %s..%s: %d steps, %.1f ms/step' % (format(s[0]['step'], ','), format(s[-1]['step'], ','), n, el / max(n, 1) * 1e3))
