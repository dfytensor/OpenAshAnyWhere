# PR #1706 发布记录（2026-12-11，用户授权「全部发布」）

- 推送：`dfytensor/flash-linear-attention` 分支 `ops/decay-max-scan`，`bc187bf..e39a757`。直连 GitHub 被重置（`Recv failure: Connection was reset`），走全局代理成功。
- PR head：`e39a757d690205924465c983917c3b5e9831ce4c`。
- 线程回复（`pulls/1706/comments/<回复 id>`，`in_reply_to` 为审查意见 id）：

| 审查意见 id | 回复 id | 内容 |
| --- | --- | --- |
| 4870189759 | 4880406425 | 必改①：初态梯度、冷启动 |
| 4870189780 | 4880407050 | 必改②：无衰减反向 |
| 4870189789 | 4880407625 | 必改③：钳位（含例子复现不出的说明） |
| 4870189809 | 4880408031 | 必改④：契约统一 |
| 4870189816 | 4880408693 | 必改⑤：varlen |
| 4870189833 | 4880409180 | 必改⑥：int64 |
| 4870189842 | 4880409581 | 建议⑦：约定 |
| 4870189852 | 4880409996 | 建议⑧：死缓冲 |
| 4870189865 | 4880410453 | 建议⑨：反向显存与网格 |
| 4870189879 | 4880410944 | 建议⑩：跨块合成 |

- 总体回复（审查正文里的 4 条 Review notes）：PR 评论 `issues/1706/comments/7603080538`。
- PR 描述：已用 `pr_body_draft.md`（表格列对齐后的版本，10,868 字符）替换；不再含已撤回的「5/7 个长度胜过 GDN」。
- Ready for review：REST 的 `PATCH pulls/1706` 不改 draft 状态（传 `draft=false` 无效），用 `gh pr ready 1706 --repo fla-org/flash-linear-attention`（GraphQL）转正；转正后 `draft=false`。
- 发布后约 2 分钟：`gh pr checks` 报「no checks reported」——上游的加速器测试是按需选择的，不是每个 PR 自动触发。
- PR 描述的第三项（依赖测试）没有打勾：`test_cyfa` / `test_gka` / `test_simple_gla` 没有在本地跑完。


## 第二、三轮评审的答复与发布（2026-12-12 10:20；用户上午授权「CUDA 回归通过后推送并回复」）

- 评审：`fla-agent-reviewer[bot]` 在 2026-12-11T10:00:49Z、23:32:41Z、2026-12-12T01:30:57Z 共三轮（后两轮 CHANGES_REQUESTED），两个阻塞项：回退路径的打包变长越界（`chunk.py:143`）；测试辅助函数 `assert_close_double` 在没有 float64 计算的设备上溢出（`tests/ops/test_decay_max_scan.py:21`）。
- 提交：`9e1d72f`（最后一块截到 `bounds[i + 1]`；`test_chunk_varlen` 走两个入口）、`13ff1e0`（比值先缩放再算；保持 `assert_close` 的约定；1e31 冷启动保留）。推送 `e39a757..13ff1e0`。
- 验证：CUDA 全量 22 通过（含 16.7 GB 的大用例）；CPU 选择 19 通过（修前 3 失败 / 13 通过）；ruff 通过；溢出在 GPU 上用 float32 强制计算模拟复现（`ratio: nan` → 9.6e-08）。
- 回复：r4896255536、r4896255688、r4896255854（越界三条）；r4896256020、r4896256127（溢出两条）；总体说明 issuecomment-7642191768。原文见 `pr_reply_fallback.md`、`pr_reply_helper.md`、`pr_reply_overall.md`，ID 见 `pr_published_round2.json`。
- 描述：替换为 `pr_body_round2.md`（12,534 字符；测试结果 19 → 22 等 7 处改动）；读回原始 JSON 核对，逐字相同。
- 如实：后两轮评审是在推送前按例重查线程时才看到的；没有 Ascend / H100，回复里写的是「模拟溢出」；autopep8 没有对后两个提交重跑（本机两个环境里都没有）。
- 未决：13ff1e0 上的加速器 CI（Ascend A2、H100）；维护者人工签字；依赖测试第三项。
