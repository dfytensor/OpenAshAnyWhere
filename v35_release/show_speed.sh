#!/bin/bash
# show_speed.sh [lines] — 查看 compile 速度实验输出（过滤编译噪声）。带管道符/引号的正则一律写在脚本里，不要内联到 wsl -lc
cd /mnt/f/OpenASH2605
grep -v -i -E 'warning|include|define|__triton|POSIX|pyconfig|features.h|in file|from /|_warn_once|Graph break|\^~|W[0-9]{4} ' speed_bench.out | tail -"${1:-25}" | cut -c1-200
