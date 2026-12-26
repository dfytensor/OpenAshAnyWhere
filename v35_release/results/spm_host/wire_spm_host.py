# -*- coding: utf-8 -*-
"""wire_spm_host.py (temp) - wire the spm_host table backends into spm.py / train_ufw.py / eval_bpb.py.
RUN ONLY AFTER the ufw_ds20 chain has printed 'chain DONE' (it edits files that chain imports).
Every edit must match exactly once; nothing is written unless all edits match. Default behaviour (--pkm_table gpu) is unchanged.
Backends (--pkm_table): gpu (original) | host_moments (V on GPU, moments in pinned host memory) | host (V + moments in anonymous
host memory; snapshots on disk) | file (V + moments in a memory-mapped file; snapshots on disk). 'host' and 'file' need --pkm_table_dir."""
import sys

sys.stdout.reconfigure(encoding='utf-8')
REPO = r'F:\OpenASH2605'
APPLY = '--apply' in sys.argv
PERSIST = "getattr(m_.table, 'persist', '') == 'snapshot'"
PERSIST_T = "getattr(model.mems[0].table, 'persist', '') == 'snapshot'"   # train_ufw.py: the wrapper is called `model` there

EDITS = {
    'spm.py': [
        ("import math\nimport mmap\nimport os\n", "import json\nimport math\nimport mmap\nimport os\n"),
        ("class _SparseGather(torch.autograd.Function):",
         "def _make_table(num_rows, row_dim, device='cuda', seed=2024, state_dtype='fp32', table_kind='gpu', table_path=None, overwrite=False):\n"
         "    \"\"\"值表后端：'gpu'（原实现，默认）/ 'host_moments'（spm_host.HostMomentTable：矩在主机锁页内存）/ 'host'（匿名主机内存 +\n"
         "    硬盘快照）/ 'file'（内存映射文件 + 硬盘快照）。接口相同，见 spm_host.py。\"\"\"\n"
         "    if table_kind == 'gpu':\n"
         "        return GpuSparseTable(num_rows, row_dim, device=device, seed=seed, state_dtype=state_dtype)\n"
         "    from spm_host import FileBackedTable, HostMomentTable\n"
         "    if table_kind == 'host_moments':\n"
         "        return HostMomentTable(num_rows, row_dim, device=device, seed=seed, state_dtype=state_dtype)\n"
         "    assert table_kind in ('host', 'file'), 'unknown table_kind %r' % (table_kind,)\n"
         "    assert table_kind == 'host' or table_path, \"table_kind='file' needs table_path\"\n"
         "    return FileBackedTable(num_rows, row_dim, path=table_path, device=device, seed=seed, state_dtype=state_dtype, overwrite=overwrite)\n"
         "\n\n"
         "class _SparseGather(torch.autograd.Function):"),
        ("    def __init__(self, hidden_size=768, n_side=512, d_half=128, d_v=512, k=8, device='cuda', seed=2024, state_dtype='fp32'):",
         "    def __init__(self, hidden_size=768, n_side=512, d_half=128, d_v=512, k=8, device='cuda', seed=2024, state_dtype='fp32',\n"
         "                 table_kind='gpu', table_path=None, table_overwrite=False):"),
        ("        self.table = GpuSparseTable(self.n_side * self.n_side, self.d_v, device=device, seed=seed, state_dtype=state_dtype)",
         "        self.table = _make_table(self.n_side * self.n_side, self.d_v, device=device, seed=seed, state_dtype=state_dtype,\n"
         "                                 table_kind=table_kind, table_path=table_path, overwrite=table_overwrite)"),
        ("                 shrink_ffn=1536, init_seed=2024, device='cuda', opt_dtype='fp32', num_layers=5):",
         "                 shrink_ffn=1536, init_seed=2024, device='cuda', opt_dtype='fp32', num_layers=5, table_kind='gpu', table_dir=None,\n"
         "                 table_fresh=False):"),
        ("'num_layers': int(num_layers)}",
         "'num_layers': int(num_layers), 'table_kind': str(table_kind), 'table_dir': (table_dir or '')}"),
        ("        self.mems = []\n        self.wraps = []\n",
         "        self.mems = []\n        self.wraps = []\n        self._snap_slot = None                                  # 快照式表：上一份续训档引用的快照槽\n"
         "        if table_kind in ('host', 'file'):\n"
         "            assert table_dir, \"table_kind %r needs table_dir (snapshots go there; use the WSL ext4 disk)\" % (table_kind,)\n"
         "            os.makedirs(table_dir, exist_ok=True)\n"),
        ("                mem = ProductKeyMemory(768, n_side, d_half, d_v, k, device=device, seed=init_seed + 7001 + n_,\n"
         "                                       state_dtype=opt_dtype)\n",
         "                mem = ProductKeyMemory(768, n_side, d_half, d_v, k, device=device, seed=init_seed + 7001 + n_,\n"
         "                                       state_dtype=opt_dtype, table_kind=table_kind,\n"
         "                                       table_path=(os.path.join(table_dir, 'pkm_L%d_live.tbl' % li) if table_kind == 'file' else None),\n"
         "                                       table_overwrite=table_fresh)\n"),
        ("    def extra_state(self):\n"
         "        return {str(n_): m_.table.state() for n_, m_ in enumerate(self.mems)}\n"
         "\n"
         "    def load_extra_state(self, st):\n"
         "        for n_, m_ in enumerate(self.mems):\n"
         "            m_.table.load_state(st[str(n_)])\n",
         "    def extra_state(self):\n"
         "        \"\"\"续训档里的表状态。GPU / 主机矩表返回张量。快照式表（host / file）返回快照元数据：先把活表写进空闲的快照槽\n"
         "        （带 SHA-256），正被上一份续训档引用的槽不动。\"\"\"\n"
         "        out = {}\n"
         "        for n_, m_ in enumerate(self.mems):\n"
         "            t = m_.table\n"
         "            if " + PERSIST + ":\n"
         "                other = 'sb' if self._snap_slot == 'sa' else 'sa'\n"
         "                out[str(n_)] = t.snapshot(os.path.join(self.cfg['table_dir'], 'pkm_L%d_%s.tbl' % (self.cfg['layers'][n_], other)))\n"
         "            else:\n"
         "                out[str(n_)] = t.state()\n"
         "        if self.mems and " + PERSIST + ":\n"
         "            self._snap_slot = other\n"
         "        return out\n"
         "\n"
         "    def load_extra_state(self, st):\n"
         "        for n_, m_ in enumerate(self.mems):\n"
         "            m_.table.load_state(st[str(n_)])            # 快照式表：load_state → restore_from，把快照恢复成新的活表\n"
         "        if self.mems and " + PERSIST + ":\n"
         "            self._snap_slot = 'sa' if os.path.basename(st['0']['file']).endswith('_sa.tbl') else 'sb'\n"
         "\n"
         "    def export_final_tables(self, out_dir):\n"
         "        \"\"\"训练结束时：把每个快照式表写成 final 快照，并把元数据（路径 + SHA-256）写到 out_dir/pkm_tables_final.json，\n"
         "        供 eval_bpb.py 加载终态（活表在进程结束后就不在了）。\"\"\"\n"
         "        metas = {}\n"
         "        for n_, m_ in enumerate(self.mems):\n"
         "            t = m_.table\n"
         "            if " + PERSIST + ":\n"
         "                metas[str(n_)] = t.snapshot(os.path.join(self.cfg['table_dir'], 'pkm_L%d_final.tbl' % self.cfg['layers'][n_]))\n"
         "        if metas:\n"
         "            p = os.path.join(out_dir, 'pkm_tables_final.json')\n"
         "            json.dump(metas, open(p + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)\n"
         "            os.replace(p + '.tmp', p)\n"
         "        return metas\n"),
    ],
    'train_ufw.py': [
        ("    ap.add_argument('--lr_pkm', type=float, default=1e-3)\n",
         "    ap.add_argument('--lr_pkm', type=float, default=1e-3)\n"
         "    ap.add_argument('--pkm_table', choices=['gpu', 'host_moments', 'host', 'file'], default='gpu',\n"
         "                    help='model pkm: where the value table and its Adam moments live. gpu = the original (all in GPU memory); '\n"
         "                         'host_moments = values in GPU memory, moments in pinned host memory; host = values and moments in anonymous '\n"
         "                         'host memory, snapshots on disk; file = values and moments in a memory-mapped file, snapshots on disk. '\n"
         "                         'host and file need --pkm_table_dir (on the WSL ext4 disk)')\n"
         "    ap.add_argument('--pkm_table_dir', default='', help='directory for the table snapshots (and live files for --pkm_table file)')\n"),
        ("        return GDNPKMWrapper(layers=layers, n_side=a.pkm_side, d_half=128, d_v=a.pkm_dv, k=a.pkm_k,\n"
         "                             shrink_ffn=a.pkm_shrink, init_seed=a.init_seed, device=dev,\n"
         "                             opt_dtype=getattr(a, 'pkm_opt_dtype', 'fp32'), num_layers=getattr(a, 'num_layers', 5))\n",
         "        tk, tdir = getattr(a, 'pkm_table', 'gpu'), (getattr(a, 'pkm_table_dir', '') or None)\n"
         "        assert tk not in ('host', 'file') or bool(tdir), \"--pkm_table host|file needs --pkm_table_dir (on the WSL ext4 disk, e.g. /var/tmp/openash_tables/<run>)\"\n"
         "        fresh = bool(getattr(a, 'fresh', False)) or not (os.path.exists(os.path.join(a.out, 'resume.pt'))\n"
         "                                                         or os.path.exists(os.path.join(a.out, 'resume_prev.pt')))\n"
         "        return GDNPKMWrapper(layers=layers, n_side=a.pkm_side, d_half=128, d_v=a.pkm_dv, k=a.pkm_k,\n"
         "                             shrink_ffn=a.pkm_shrink, init_seed=a.init_seed, device=dev,\n"
         "                             opt_dtype=getattr(a, 'pkm_opt_dtype', 'fp32'), num_layers=getattr(a, 'num_layers', 5),\n"
         "                             table_kind=tk, table_dir=tdir, table_fresh=fresh)\n"),
        ("        if a.model == 'pkm':\n"
         "            # 值表以 bf16 单独保存",
         "        if a.model == 'pkm' and not " + PERSIST_T + ":                        # 快照式表的终态由 export_final_tables 落盘，不另存\n"
         "            # 值表以 bf16 单独保存"),
        ("                if a.model == 'pkm' and step == max_step:\n"
         "                    model.export_ssd_bins(a.out, tag='final')\n",
         "                if a.model == 'pkm' and step == max_step:\n"
         "                    if " + PERSIST_T + ":\n"
         "                        model.export_final_tables(a.out)\n"
         "                    model.export_ssd_bins(a.out, tag='final')\n"),
        # gradient accumulation (deeper backbones that do not fit at the full batch size)
        ("    ap.add_argument('--batch_size', type=int, default=32)\n",
         "    ap.add_argument('--batch_size', type=int, default=32)\n"
         "    ap.add_argument('--accum', type=int, default=1,\n"
         "                    help='gradient accumulation micro-steps: the batch of --batch_size windows is split along the batch dimension '\n"
         "                         'and forwarded in accum equal slices (each loss divided by accum). The optimizer step is the same as for '\n"
         "                         'the full batch up to floating-point summation order; use it when the full batch does not fit in GPU memory.')\n"),
        ("            win = win_cpu.to(DEV, non_blocking=True)\n"
         "            with AC:\n"
         "                loss, _ = model.forward_loss(win[:, :-1], win[:, 1:])\n"
         "            loss.backward()\n",
         "            win = win_cpu.to(DEV, non_blocking=True)\n"
         "            if a.accum > 1 and win.shape[0] % a.accum == 0:\n"
         "                # 梯度累积：一个 batch 沿批维等分成 accum 份依次前向反向（每份损失除以 accum）。PKM 的行梯度在各份之间自动累加\n"
         "                # （table._pending），裁剪与 step 仍在累积之后；与整批只差浮点求和顺序。\n"
         "                mb = win.shape[0] // a.accum\n"
         "                for s_ in range(a.accum):\n"
         "                    w_ = win[s_ * mb:(s_ + 1) * mb]\n"
         "                    with AC:\n"
         "                        loss_, _ = model.forward_loss(w_[:, :-1], w_[:, 1:])\n"
         "                    (loss_ / a.accum).backward()\n"
         "                    if s_ == 0:\n"
         "                        loss = loss_.detach()\n"
         "            else:\n"
         "                with AC:\n"
         "                    loss, _ = model.forward_loss(win[:, :-1], win[:, 1:])\n"
         "                loss.backward()\n"),
        # continue from a finished run (--init_resume_from): used e.g. by DS40 / DA40, which go on from the DS20 / DA20 endpoints
        ("    ap.add_argument('--fresh', action='store_true', help='ignore any existing resume.pt')\n",
         "    ap.add_argument('--fresh', action='store_true', help='ignore any existing resume.pt')\n"
         "    ap.add_argument('--init_resume_from', default='',\n"
         "                    help='continue from a finished run: path to its resume.pt (with the .sha sidecar). Used only while this run has no '\n"
         "                         'resume file of its own. Step numbers continue from the loaded step (token accounting of the whole lineage); the '\n"
         "                         'learning-rate schedule (warmup + cosine over --steps NEW steps), the data order and the PKM aux-bias window '\n"
         "                         'restart from it.')\n"),
        ("        for cand in (rpath, ppath):\n"
         "            if not (os.path.exists(cand) and os.path.exists(cand + '.sha')):\n"
         "                continue\n",
         "        cands = [rpath, ppath]\n"
         "        if a.init_resume_from and not any(os.path.exists(c) for c in cands):\n"
         "            cands.append(a.init_resume_from)                 # 接着训：本目录还没有自己的续训档时，以指定运行结束时的续训档为起点\n"
         "        for cand in cands:\n"
         "            if not (os.path.exists(cand) and os.path.exists(cand + '.sha')):\n"
         "                continue\n"),
        ("    start_step = 0\n    if a.fresh:\n",
         "    start_step, sched_origin = 0, 0\n    if a.fresh:\n"),
        ("            start_step = int(st['step'])\n"
         "            log({'msg': 'resumed', 'from_step': start_step, 'file': os.path.basename(cand)})\n",
         "            start_step = int(st['step'])\n"
         "            log({'msg': 'resumed', 'from_step': start_step, 'file': os.path.basename(cand)})\n"
         "            if cand == a.init_resume_from:\n"
         "                sched_origin = start_step                     # 接着训：学习率计划与数据顺序从这里重新开始，步号连续\n"
         "                log({'msg': 'continued', 'from_file': a.init_resume_from, 'origin_step': start_step, 'new_steps': a.steps,\n"
         "                     'new_train_parts': train_parts})\n"),
        ("    max_step = a.stop_after if a.stop_after > 0 else a.steps\n",
         "    max_step = sched_origin + (a.stop_after if a.stop_after > 0 else a.steps)\n"),
        ("    def batch_idx_for(s_):\n"
         "        k_ = (s_ - 1) % steps_per_epoch\n"
         "        ep_ = (s_ - 1) // steps_per_epoch\n",
         "    def batch_idx_for(s_):\n"
         "        k_ = (s_ - 1 - sched_origin) % steps_per_epoch        # 接着训：新数据从第 0 个窗口排起\n"
         "        ep_ = (s_ - 1 - sched_origin) // steps_per_epoch\n"),
        ("    def lr_scale(step):\n"
         "        if step <= a.warmup:\n"
         "            return step / max(1, a.warmup)\n"
         "        p = (step - a.warmup) / max(1, a.steps - a.warmup)\n",
         "    def lr_scale(step):\n"
         "        s_ = step - sched_origin                               # 接着训：warmup + 余弦按「新的 --steps 步」从头排\n"
         "        if s_ <= a.warmup:\n"
         "            return s_ / max(1, a.warmup)\n"
         "        p = (s_ - a.warmup) / max(1, a.steps - a.warmup)\n"),
        ("                model.spm_step(lr=a.lr_pkm * sc, update_aux=(step <= int(a.steps * 0.90)))\n",
         "                model.spm_step(lr=a.lr_pkm * sc, update_aux=((step - sched_origin) <= int(a.steps * 0.90)))\n"),
    ],
    'eval_bpb.py': [
        ("                          num_layers=int(cfg.get('num_layers') or 5)).cuda()\n"
         "        tb_p = os.path.join(out_dir, 'pkm_tables.pt')\n"
         "        tb = torch.load(tb_p, map_location='cpu', weights_only=True)\n"
         "        with torch.no_grad():\n"
         "            for n_, mem in enumerate(m.mems):\n"
         "                mem.table.V.copy_(tb[str(n_)].to(device='cuda', dtype=mem.table.V.dtype))\n",
         "                          num_layers=int(cfg.get('num_layers') or 5),\n"
         "                          opt_dtype=str(cfg.get('opt_dtype') or 'fp32'),\n"
         "                          table_kind=str(cfg.get('table_kind') or 'gpu'), table_dir=(cfg.get('table_dir') or None)).cuda()\n"
         "        fin = os.path.join(out_dir, 'pkm_tables_final.json')\n"
         "        if getattr(m.mems[0].table, 'persist', '') == 'snapshot':      # 快照式表：从训练结束时的 final 快照恢复终态\n"
         "            metas = json.load(open(fin, encoding='utf-8'))\n"
         "            for n_, mem in enumerate(m.mems):\n"
         "                mem.table.load_state(metas[str(n_)])\n"
         "        else:\n"
         "            tb_p = os.path.join(out_dir, 'pkm_tables.pt')\n"
         "            tb = torch.load(tb_p, map_location='cpu', weights_only=True)\n"
         "            with torch.no_grad():\n"
         "                for n_, mem in enumerate(m.mems):\n"
         "                    mem.table.V.copy_(tb[str(n_)].to(device='cuda', dtype=mem.table.V.dtype))\n"),
    ],
}

out = {}
for fn, edits in EDITS.items():
    t = open(REPO + '\\' + fn, encoding='utf-8').read().replace('\r\n', '\n')
    for i, (old, new) in enumerate(edits):
        n = t.count(old)
        if n != 1:
            print('MISMATCH %s edit #%d: found %d times' % (fn, i + 1, n))
            sys.exit(1)
        t = t.replace(old, new)
    out[fn] = t
    print('%s: %d edits matched exactly once' % (fn, len(edits)))
if APPLY:
    for fn, t in out.items():
        open(REPO + '\\' + fn, 'w', encoding='utf-8', newline='\n').write(t)
    print('APPLIED to spm.py, train_ufw.py, eval_bpb.py')
else:
    print('dry run only (pass --apply after the ufw_ds20 chain is DONE)')
