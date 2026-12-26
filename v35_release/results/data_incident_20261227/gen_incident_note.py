# -*- coding: utf-8 -*-
"""gen_incident_note.py (temp) - the data-integrity incident note (part-001 silent corruption, 2026-12-27), figures from the logs."""
import json
import os
import re
import sys

sys.stdout.reconfigure(encoding='utf-8')
R = r'E:\OpenASH_loom'
TMP = r'C:\Users\Administrator\AppData\Local\Temp\opencode'
st = lambda n: open(os.path.join(R, n + '_status.txt'), encoding='utf-8').read().splitlines()
pick = lambda lines, key: next(l_.split(' ' + key + ' ')[1] for l_ in lines if key in l_)
t_done3 = pick(st('ufw_lr3e4'), 'chain DONE')
t_start6 = [l_ for l_ in st('ufw_lr6e4') if 'attempt 1 start' in l_][0].split('start ')[1]
t_done6 = pick(st('ufw_lr6e4'), 'chain DONE')
t_smoke = [l_ for l_ in st('ufw_lr1e3') if 'SMOKE PASS' in l_]
qlog = open(os.path.join(TMP, 'queue_lr_da20.out'), encoding='utf-16', errors='replace').read().splitlines()   # PowerShell `*>` writes UTF-16
t_fail = next(l_ for l_ in qlog if 'SMOKE FAILED' in l_).split(') ')[1]
t_ok = [l_ for l_ in st('ufw_lr1e3') if 'SMOKE PASS' in l_][-1].split(') ')[1]
man = json.load(open(r'F:\OpenASH_data\ufw_zh_tokens\manifest.json', encoding='utf-8'))
n_tok, want = man['part-001']['tokens'], man['part-001']['u16_sha256']
diff = open(TMP + r'\diff_corrupt.out', encoding='utf-16').read()      # written through PowerShell Tee-Object (UTF-16)
m = re.search(r'differing tokens \(uint16\): (\d+) of (\d+)', diff)
n_bad = int(m.group(1))
assert int(m.group(2)) == n_tok and n_bad == 4
toks = [int(x) for x in re.findall(r'token (\d+): good\s+(\d+) -> corrupt\s+(\d+)', diff) and [y[0] for y in re.findall(r'token (\d+): good\s+(\d+) -> corrupt\s+(\d+)', diff)]]
pairs = re.findall(r'token (\d+): good\s+(\d+) -> corrupt\s+(\d+) \| xor\s+(\d+)', diff)
W, T = 385, 104088 * 32 * 384
md = f'''### ⚠️ 数据完整性事故（2026-12-27 00:31）：分片 001 的 token 文件发生静默损坏——4 个 token 各翻转 1 个比特；校验门拦住了它，文件已按原件精确还原

**结论先行**：学习率筛选第三臂（`ufw_lr1e3`）启动时，数据校验门发现 `part-001.u16.npy` 的 SHA-256 与登记值不符，拒绝加载、链在冒烟阶段失败（{t_fail}）。事后确认是盘上文件的内容变了：571,201,521 个 token 里有 **{n_bad} 个**各翻转了同一个比特位。两小时前启动的第二臂校验还是通过的。处置：保全证据 → 用原始 parquet 重新分词 → 确认重新生成的文件与登记哈希逐位一致 → 替换 → 40 片全量重校验通过 → 队列重启（{t_ok}）。

**损坏的形态**（`diff_corrupt.out`）
- 变化的 {n_bad} 个 token：{', '.join('第 %s 个 %s → %s' % (format(int(a), ','), b, c) for a, b, c, _ in pairs)}；每个的异或值都是 {pairs[0][3]}（第 4 位翻转），全部落在 134 个字节的范围内。翻转后仍是合法的 token 编号。
- 文件大小（1,142,403,170 字节）、修改时间（12-14 09:31:30）都没变；在 Windows 侧原生读取连算四次都是同一个错误哈希，其余 39 个分片完好；两块盘都自报健康、无错误计数。这是瞬态硬件错误的样子（主机内存不带校验；12-14 的 CM-MoE v3 期间也记录过一次 cache-line 位翻转），不是成片坏死，也和 9p 挂载无关。

**时间线与受影响的运行**
- 第二臂 `ufw_lr6e4` 启动并校验通过：{t_start6}；完赛 {t_done6}。损坏发生在它启动之后、{t_fail} 之前。
- **`ufw_lr3e4` 不受影响**：它比损坏早完赛（{t_done3}）。
- **`ufw_lr6e4` 的结果保留，不重跑。** 理由是影响有明确上限：坏掉的 {n_bad} 个 token 只落在 2 个训练窗口里（全库 1,330 万个窗口）；即使这 2 个窗口恰好在它训练期间被抽到、并且恰好在损坏之后从盘上重读，也只是 {T:,} 个训练 token 里有 {n_bad} 个目标错了（占 {n_bad / T * 1e9:.2f} 十亿分之一）。留出集是分片 010，完好。
- 没有任何运行在「启动时就校验失败」的情况下训练过——校验门是失败即拒。

**还原是怎么做到逐位一致的**：分词脚本对同一片 parquet 是确定性的。重新分词第 001 片（628 秒，12 个进程）得到的文件 SHA-256 = `{want[:16]}…`，与 `manifest.json` 里 12-14 登记的值完全相同；12-19 对分词脚本的改动（去掉两条坏词条）不影响这一片。清单不需要改。

**留下的东西**：损坏副本与事故前的清单在 `F:\\OpenASH_loom_archive\\_corrupt_20261227\\`；比对脚本与输出归档在 `v35_release/results/data_incident_20261227/`（连同队列驱动的日志——重启队列时状态文件被驱动清空，冒烟失败的记录只在那里）。

**教训与不变的做法**：这次是「启动时校验」拦住的；训练中途不会重校验。一个运行启动后文件在盘上变了，靠的是页缓存里的那份旧内容才没事——这一点无法事后证明，只能像上面那样给出影响上限。登记哈希 + 失败即拒的做法继续不变。


'''
open(os.path.join(TMP, 'incident_note.md'), 'w', encoding='utf-8', newline='\n').write(md)
print('lr3e4 done %s | lr6e4 start %s, done %s | lr1e3 smoke failed %s, smoke passed after repair %s' % (t_done3, t_start6, t_done6, t_fail, t_ok))
print('bad tokens:', pairs, '| fraction of trained tokens in an LR arm: %.2e' % (n_bad / T))
