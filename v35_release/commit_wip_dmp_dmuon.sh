#!/bin/bash
# commit_wip_dmp_dmuon.sh — 阶段性提交：状态位置码本 v53dmp + DMuon 接入（发射前检查通过；预注册与发射另行提交）
cd /mnt/f/OpenASH2605
# 初始化基线更新为 62 个变体（先确认 62/0）
wsl_venv/bin/python -u init_regression.py check init_baseline.json > init_regression_check62.out 2>&1
if grep -q "62 archs compared, 0 differ" init_regression_check62.out; then
  wsl_venv/bin/python -u init_regression.py save init_baseline.json > init_regression_save62.out 2>&1
  echo "baseline: $(tail -1 init_regression_save62.out)"
else
  echo "CHECK DID NOT SHOW 62/0 - baseline NOT updated"; tail -3 init_regression_check62.out
fi
/mnt/f/OpenASH2605/.venv/Scripts/python.exe -c "import sys; sys.path.insert(0, r'F:\\OpenASH2605'); exec(open(r'F:\\OpenASH2605\\sync_release.py', encoding='utf-8').read())" 2>&1 | head -1
git add open_ash_v3.py train_ab.py regress_shift_decode.py smoke_dmp.py smoke_dmp.out launch_dmp_checks.sh run_smoke_dmp.sh \
        dmp_checks_status.sh init_regression_dmp.out init_regression_check62.out init_regression_save62.out init_baseline.json \
        dmuon_single.py test_dmuon_single.py test_dmuon_single.out run_test_dmuon_single.sh install_dmuon_wsl.sh dmuon_probe.sh \
        profile_step.py profile_step.out run_profile_step.sh profile_leaf.py run_profile_leaf.sh \
        test_optim_integration.sh optim_test_summary.py test_optim_integration_finish.sh lr_probe.sh prelaunch_a.sh \
        optim_test_status.sh dmuon_test_status.sh dmuon_importtime.sh dmuon_importtime.raw ad_a_crash_check.sh \
        wsl_teardown_forensics.ps1 wsl_teardown_forensics.out proc_360_check.ps1 proc_360_check.out \
        verdict_recall5.py chain_recall5.sh run_recall5_bench.sh recall5_supervise.sh bench_longrange.py v35_release 2>&1 | grep -v -E "LF will be replaced|warning:" | head -5
git status --short | grep -v '^??' | head -40
