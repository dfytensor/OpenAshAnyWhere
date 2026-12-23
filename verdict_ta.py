# -*- coding: utf-8 -*-
"""verdict_ta.py — UFW-TA 机械判读（按 REPORT_v35.md「预注册：UFW-TA」逐条判定，不事后改尺子）。
用法：python verdict_ta.py [--a /mnt/e/OpenASH_loom/ufw_a] [--ta /mnt/e/OpenASH_loom/ufw_ta]
判据：
  1. 通过线：TA 的 BPB <= A 的 BPB × 0.97（比 A 低 >= 3.0%）→「换分词器值得」；
  2. 明确负结果：TA 的 BPB > A 的 BPB × 1.05；
  3. 只记录、不进判据：与 DA10 / DS10 的 BPB 的位置关系，ms/step 与墙钟时间对 A 的比值。
     ppl@384/1024/2048 与召回探针跨分词器不可比，本脚本不读。
BPB 取自链写出的 E:\\OpenASH_loom\\<name>_bpb.out（eval_bpb.py 的输出），并核对两条运行用的是同一批文档与字节数。"""
import argparse
import json
import os
import re
import statistics
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
LINE = 0.03          # 通过线：BPB 至少低 3.0%
NEG = 0.05           # 明确负结果：BPB 高 5% 以上
REF_BPB = {'DA10 (10 层稠密, 5.13B token)': 1.2233, 'DS10 (DA10 + 盘上容量)': 1.2022, 'MiniCPM5-1B-Base': 1.0304}


def bpb_of(out_path, name):
    txt = open(out_path, encoding='utf-8').read().splitlines()
    head = next((l_ for l_ in txt if l_.startswith('BPB set:')), '')
    m = re.match(r'BPB set: (\d+) docs \| (\d+) bytes \| (\d+) tokens', head)
    assert m, 'no BPB set header in %s' % out_path
    line = next((l_ for l_ in txt if l_.startswith(name + ' (')), '')
    assert line, 'no "%s (" line in %s' % (name, out_path)
    k = re.match(r'%s \((\w+)\)\s+tokens\s+(\d+) \| nats/token ([\d.]+) \| BPB ([\d.]+)' % name, line)
    assert k, 'cannot parse: %s' % line
    return {'docs': int(m.group(1)), 'bytes': int(m.group(2)), 'set_tokens': int(m.group(3)), 'kind': k.group(1),
            'tokens': int(k.group(2)), 'nats': float(k.group(3)), 'bpb': float(k.group(4))}


def run_info(d):
    recs = [json.loads(l_) for l_ in open(os.path.join(d, 'log.jsonl'), encoding='utf-8') if l_.strip()]
    mdl = next(r for r in recs if r.get('msg') == 'model')
    data = next(r for r in recs if r.get('msg') == 'data')
    timed = [r['ms_step'] for r in recs if 'ms_step' in r]
    ms = statistics.median(timed[int(len(timed) * 0.9):]) if timed else float('nan')
    t_first = next(r['t'] for r in recs if r.get('step') == 1 and 'loss' in r)
    done = next((r for r in recs if r.get('msg') == 'done'), None)
    killed = next((r for r in recs if r.get('msg') == 'KILLED_BY_GATE'), None)
    return {'vocab': int(mdl.get('vocab_size') or 23004), 'params': int(mdl['gpu_params']), 'steps': int(data['steps']),
            'train_tokens': int(data['train_tokens']), 'windows': int(data['train_windows']),
            'ms': ms, 'wall_h': ((done or {'t': recs[-1]['t']})['t'] - t_first) / 3600.0, 'done': bool(done), 'killed': killed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', default='/mnt/e/OpenASH_loom/ufw_a')
    ap.add_argument('--ta', default='/mnt/e/OpenASH_loom/ufw_ta')
    a = ap.parse_args()
    ra, rt = run_info(a.a), run_info(a.ta)
    ba, bt = bpb_of(a.a + '_bpb.out', os.path.basename(a.a)), bpb_of(a.ta + '_bpb.out', os.path.basename(a.ta))

    print('=== UFW-TA Mechanical Verdict (A recipe with the OpenASHVoc2 u16 tokenizer vs A; equal tokens, equal steps) ===')
    for tag, r, b in (('A ', ra, ba), ('TA', rt, bt)):
        print('%s: vocab %5d | params %11d | steps %7s | trained tokens %13s | corpus tokens %13s | ms/step %3.0f | wall %.1f h | done %s | killed %s | BPB %.4f' % (
            tag, r['vocab'], r['params'], f'{r["steps"]:,}', f'{r["steps"] * 32 * 384:,}', f'{r["train_tokens"]:,}', r['ms'], r['wall_h'],
            r['done'], bool(r['killed']), b['bpb']))
    same_set = (ba['docs'], ba['bytes']) == (bt['docs'], bt['bytes'])
    print('BPB set: %d docs | %d bytes | identical for both runs: %s | tokens on the set: A %d (%.3f bytes/token) | TA %d (%.3f bytes/token)' % (
        bt['docs'], bt['bytes'], same_set, ba['tokens'], ba['bytes'] / ba['tokens'], bt['tokens'], bt['bytes'] / bt['tokens']))
    assert same_set, 'the two runs were not evaluated on the same documents/bytes'
    assert rt['done'] and not rt['killed'], 'TA did not finish cleanly'
    assert ra['steps'] == rt['steps'] == 208176, 'TA is not the equal-steps comparison that was pre-registered'
    assert rt['vocab'] == 65536 and ra['vocab'] == 23004, 'unexpected vocabulary sizes'

    d = bt['bpb'] / ba['bpb'] - 1.0
    print('\nDelta BPB (TA / A - 1): %+.2f%%   [A %.4f -> TA %.4f]' % (d * 100.0, ba['bpb'], bt['bpb']))
    print('Time  : ms/step %.0f vs %.0f (x%.2f) | wall %.1f h vs %.1f h (x%.2f)' % (
        rt['ms'], ra['ms'], rt['ms'] / ra['ms'], rt['wall_h'], ra['wall_h'], rt['wall_h'] / ra['wall_h']))

    c1 = bt['bpb'] <= ba['bpb'] * (1.0 - LINE)
    c2 = bt['bpb'] > ba['bpb'] * (1.0 + NEG)
    print('\n=== Criteria ===')
    print('  [1] Pass line  (BPB <= A x 0.97 = %.4f): %s' % (ba['bpb'] * (1.0 - LINE), 'PASS' if c1 else 'FAIL'))
    print('  [2] Clear negative (BPB > A x 1.05 = %.4f): %s' % (ba['bpb'] * (1.0 + NEG), 'YES' if c2 else 'no'))
    verdict = 'PASS (worth switching the tokenizer)' if c1 else ('CLEAR NEGATIVE (worse than A by more than 5%)' if c2
                                                                  else 'NOT WORTH SWITCHING ON ITS OWN (below the 3.0% line)')
    print('\nOVERALL VERDICT: %s' % verdict)
    print('\n=== Reference points (not criteria) ===')
    for k, v in REF_BPB.items():
        print('  %-32s BPB %.4f | TA is %+.1f%% above it' % (k, v, 100.0 * (bt['bpb'] / v - 1.0)))


if __name__ == '__main__':
    main()
