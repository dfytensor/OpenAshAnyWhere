#!/bin/bash
# ds40_weight_scan.sh (temp) - corruption check of the DS40 final weights (CPU only): non-finite count, outliers, max |x| vs the DS20 start.
cd /mnt/f/OpenASH2605 || exit 3
wsl_venv/bin/python - <<'EOF'
import torch, gc
def stats(v):
    v = v.detach()
    nf = 0
    for i in range(0, v.numel(), 1 << 24):                 # 16M-element chunks
        nf += int((~torch.isfinite(v.reshape(-1)[i:i + (1 << 24)].float())).sum())
    a = v.reshape(-1)
    step = max(1, a.numel() // 4000000)
    s = a[::step].float().abs()
    q = float(torch.quantile(s, 0.9999)) if s.numel() > 1000 else float(s.max()) if s.numel() else 0.0
    mx = float(s.max()) if s.numel() else 0.0
    # exact max and outlier count on the full tensor, chunked
    out, mxf = 0, 0.0
    thr = max(8 * q, 1e-6)
    for i in range(0, a.numel(), 1 << 24):
        c = a[i:i + (1 << 24)].float()
        mxf = max(mxf, float(c.abs().max()))
        out += int((c.abs() > thr).sum())
    return nf, out, mxf, q

def scan(name, sd, ref=None):
    tot = bad = 0
    rows = []
    for k, v in sd.items():
        nf, out, mx, q = stats(v)
        tot += 1; bad += nf + out
        extra = ''
        flag = nf or out
        if ref is not None and k in ref:
            rm = float(ref[k].float().reshape(-1)[::max(1, ref[k].numel() // 4000000)].abs().max())
            ratio = mx / max(rm, 1e-12)
            extra = ' | DS20-start max %.4g, ratio %.2f' % (rm, ratio)
            if ratio > 4.0: flag = True
        if flag:
            rows.append('   %-44s numel %10d nonfinite %d outliers(>8x q99.99) %d max %.4g q %.3g%s' % (k, v.numel(), nf, out, mx, q, extra))
    print('%s: tensors %d, flagged tensors %d' % (name, tot, len(rows)))
    for r in rows[:30:]: print(r)

st = torch.load('/mnt/e/OpenASH_loom/ufw_ds20/resume.pt', map_location='cpu', weights_only=True)
ref_m = {k: v.clone() for k, v in st['model'].items()}
ref_t = {}
try:
    for k, v in (st.get('pkm_tables') or {}).items():
        if torch.is_tensor(v): ref_t[str(k)] = v.clone()
except Exception as e:
    print('pkm ref unavailable:', repr(e)[:120])
del st; gc.collect()
m40 = torch.load('/mnt/e/OpenASH_loom/ufw_ds40/model.pt', map_location='cpu', weights_only=True)
scan('DS40 model.pt (final, step 1,804,589) vs DS20 resume.pt model', m40, ref_m)
t40 = torch.load('/mnt/e/OpenASH_loom/ufw_ds40/pkm_tables.pt', map_location='cpu', weights_only=True)
scan('DS40 pkm_tables.pt (bf16 value tables) vs DS20 resume.pt pkm_tables', t40, ref_t)
print('done')
EOF
