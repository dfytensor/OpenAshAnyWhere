#!/bin/bash
# chk_accept_env.sh — 验收链（SFT / C-Eval / GRPO）在 WSL 下的环境检查：依赖、路径、数据文件
cd /mnt/f/OpenASH2605
wsl_venv/bin/python - <<'EOF' 2>&1 | grep -v -i -E "warning|include|define|__triton|POSIX|pyconfig|features.h|in file|from /"
import glob, os, sys
sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
for mod in ('pandas', 'pyarrow', 'torch'):
    try:
        m = __import__(mod)
        print('%-8s OK %s' % (mod, getattr(m, '__version__', '')))
    except Exception as e:
        print('%-8s MISSING %r' % (mod, e))
try:
    from open_ash_voc import OpenASHVoc
    from config import agent_voc_path
    print('agent_voc_path =', agent_voc_path, '| exists:', os.path.exists(agent_voc_path))
except Exception as e:
    print('open_ash_voc / config import failed:', repr(e)[:200])
try:
    from baseline_fla import build_gdn, FlaLMWrapper
    print('baseline_fla OK: FlaLMWrapper has forward_loss:', hasattr(FlaLMWrapper, 'forward_loss'))
except Exception as e:
    print('baseline_fla import failed:', repr(e)[:200])
import train_ab
src = open(train_ab.__file__, encoding='utf-8').read()
print('train_ab.build has a gdn branch:', "'gdn'" in src or 'full_gdn' in src)
d = '/mnt/f/OpenASH2605/ceval_data'
dev = sorted(glob.glob(d + '/*_dev.parquet'))
val = sorted(glob.glob(d + '/*_val.parquet'))
print('ceval_data: %d dev files, %d val files' % (len(dev), len(val)))
sft = '/mnt/f/OpenASH2605/minimind_data/sft_cached_60000_384.pt'
print('sft data exists:', os.path.exists(sft), '| %.1f MB' % (os.path.getsize(sft) / 1e6) if os.path.exists(sft) else '')
EOF
echo "=== earlier acceptance outputs (for reference) ==="; ls -la --time-style=+%F ceval_*.json grpo_*.json 2>/dev/null | cut -c1-100 | head -12
ls -d /mnt/f/OpenASH2605/sft_v53f1 /mnt/f/OpenASH2605/grpo_v53f1 /mnt/f/OpenASH2605/grpo_v53f1_c 2>/dev/null
