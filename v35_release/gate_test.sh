#!/bin/bash
# gate_test.sh — 源码完整性门的正确写法测试：WSL git（默认）/ WSL git + autocrlf / Windows git（interop）
cd /mnt/f/OpenASH2605
echo "=== WSL git, default config ==="
git diff --quiet HEAD -- '*.py' '*.sh'; echo "exit=$? | autocrlf=$(git config --get core.autocrlf) filemode=$(git config --get core.filemode)"
echo "=== WSL git, -c core.autocrlf=true ==="
git -c core.autocrlf=true diff --quiet HEAD -- '*.py' '*.sh'; echo "exit=$?"
echo "=== WSL git, ignoring CR at EOL and mode bits ==="
git -c core.autocrlf=true -c core.filemode=false diff --quiet --ignore-cr-at-eol HEAD -- '*.py' '*.sh'; echo "exit=$?"
echo "=== Windows git via interop ==="
if command -v git.exe > /dev/null 2>&1; then
  git.exe diff --quiet HEAD -- '*.py' '*.sh'; echo "exit=$? | autocrlf=$(git.exe config --get core.autocrlf)"
else
  echo "git.exe not on PATH"
fi
echo "=== files differing under the WSL default view (first 8) ==="
git diff --stat HEAD -- '*.py' '*.sh' | head -8
echo "=== does any tracked .py/.sh differ in CONTENT (CR-insensitive)? ==="
git -c core.autocrlf=true -c core.filemode=false diff --stat --ignore-cr-at-eol HEAD -- '*.py' '*.sh' | tail -3
