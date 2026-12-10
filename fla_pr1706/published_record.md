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
