#!/bin/bash
# wsl_quick_state.sh — WSL 当前状态一行
echo "now $(date '+%F %T') | WSL uptime: $(uptime | sed 's/.*up //; s/,.*load.*//') | procs: $(pgrep -fa 'python|train_ab|probe_|profile_' | grep -v pgrep | wc -l)"
pgrep -fa 'python|probe_|profile_|prelaunch' | grep -v pgrep | cut -c1-100
