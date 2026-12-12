# -*- coding: utf-8 -*-
"""est_table.py — 精确槽位转移表（EST 头的核心；纯 torch，可微，CPU / GPU 通用；2026-12-12 设计草案的第一版）。
    表 E ∈ R^{B × A × D}：每个槽位只存最近一次写入的值（地址是 one-hot 的「按槽位取最新」= max 型表的精确版，不需要 dense 扫描）。
    位置 t 上因果地做两步（prev1 = ids[t−1]，prev2 = ids[t−2]；窗口开头的两个 id 由状态携带，-1 = 没有）：
      写：aw_t = hash(prev2_t, prev1_t)        → E[aw_t] ← value_t        （「以 t−1 结尾的上下文 → token t」）
      读：aq_t = hash(prev1_t, ids[t])          → r_t    = E[aq_t]          （「以当前 token 结尾的上下文，上次后面跟的是谁」；从未出现 → 表的初值）
    读发生在位置 t 的写之后（与逐 token 解码的顺序一致：先写、后读）。
    实现：窗口内 same[b, s, t] = (aw_s == aq_t 且 s ≤ t) 的 (B, T, T) 布尔矩阵，与 A 无关；取最后一次写入，否则查窗口开始时的表。
    状态：表 E（B, A, D）与最后两个 token id。梯度流向 value 与 E0。
"""
import torch


def slot_hash2(a, b, A):
    """二元组 → 槽位：64 位混合后取模。a, b: int64 张量（取值 < 23004，乘 2.65e9 不溢出 int64）。"""
    return (a * 2654435761 + b * 40503) % A


def slot_table(ids, value, E0, prev1, prev2, A):
    """ids: (B, T) long；value: (B, T, D) 要写的值（value_t = token t 的值）；E0: (B, A, D) 窗口开始时的表；
    prev1, prev2: (B,) long，窗口前最后的两个 token（prev1 = ids[t−1] 在 t = 0 处的取值；序列开头用 -1）。
    返回 r: (B, T, D) 每个位置的读出；E1: (B, A, D) 窗口结束时的表。"""
    B, T = ids.shape
    D, dev = value.shape[-1], ids.device
    p1 = torch.cat([prev1[:, None], ids[:, :-1]], 1)                  # ids[t−1]
    p2 = torch.cat([prev2[:, None], p1[:, :-1]], 1)                   # ids[t−2]
    aw, aq = slot_hash2(p2, p1, A), slot_hash2(p1, ids, A)
    # same[b, s, t]：位置 s 的写地址 == 位置 t 的读地址，且 s ≤ t（先写后读；读只看当前及之前的写入）
    #   注意 torch.triu[i, j] 在 i ≤ j 处为 1——第一版误用了 tril（行 ≥ 列），读出了「之后」的写入，被测试抓到
    same = (aw[:, :, None] == aq[:, None, :]) & torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev))
    has = same.any(1)                                                  # (B, T)
    last = (T - 1 - same.flip(1).to(torch.int64).argmax(1)).clamp(min=0)
    r = torch.where(has[..., None], value.gather(1, last[..., None].expand(-1, -1, D)),
                    E0.gather(1, aq[..., None].expand(-1, -1, D)))
    idx = torch.full((B, A), -1, dtype=torch.long, device=dev)
    idx.scatter_reduce_(1, aw, torch.arange(T, device=dev)[None].expand(B, -1), reduce='amax', include_self=True)
    E1 = torch.where((idx >= 0)[..., None], value.gather(1, idx.clamp(min=0)[..., None].expand(-1, -1, D)), E0)
    return r, E1, (ids[:, -1], p1[:, -1])                              # 新的 (prev1, prev2) = (最后一个 token, 倒数第二个) 给下一个窗口


def slot_table_naive(ids, value, E0, prev1, prev2, A):
    """参考实现：逐位置循环。返回 (r, E1)。"""
    B, T = ids.shape
    E = E0.clone()
    r = torch.zeros_like(value)
    for b in range(B):
        q1, q2 = int(prev1[b]), int(prev2[b])
        for t in range(T):
            cur = int(ids[b, t])
            E[b, int(slot_hash2(torch.tensor(q2), torch.tensor(q1), A))] = value[b, t]
            r[b, t] = E[b, int(slot_hash2(torch.tensor(q1), torch.tensor(cur), A))]
            q2, q1 = q1, cur
    return r, E
