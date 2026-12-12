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


def _ngram_keys_slots(ids, prev, A, ngram):
    """计算 n-gram（2 或 3）的精确无损 64 位键（wk / qk ≥ 0；空槽哨兵 -1）与槽位哈希（aw / aq ∈ [0, A)），以及窗口末尾的 prev_new。
    要求 token id ∈ [-1, 32766]（词表 23004 < 2^15 − 1），每位宽 15 bit，3-gram 键 ≤ 2^45 − 1，绝不溢出 int64。"""
    p1 = torch.cat([prev[:, 0:1], ids[:, :-1]], 1)
    p2 = torch.cat([prev[:, 1:2], p1[:, :-1]], 1)
    if ngram == 2:
        a1, a2, a0 = p2 + 1, p1 + 1, ids + 1
        wk = (a1 << 15) | a2
        qk = (a2 << 15) | a0
        aw = (a1 * 2654435761 + a2 * 40503) % A
        aq = (a2 * 2654435761 + a0 * 40503) % A
        prev_new = torch.stack([ids[:, -1], p1[:, -1]], 1)
    elif ngram == 3:
        p3 = torch.cat([prev[:, 2:3], p2[:, :-1]], 1)
        a3, a2, a1, a0 = p3 + 1, p2 + 1, p1 + 1, ids + 1
        wk = (a3 << 30) | (a2 << 15) | a1
        qk = (a2 << 30) | (a1 << 15) | a0
        aw = (a3 * 2654435761 + a2 * 40503 + a1 * 2246822519) % A
        aq = (a2 * 2654435761 + a1 * 40503 + a0 * 2246822519) % A
        prev_new = torch.stack([ids[:, -1], p1[:, -1], p2[:, -1]], 1)
    else:
        raise ValueError('ngram must be 2 or 3, got %r' % (ngram,))
    return wk, qk, aw, aq, prev_new


def slot_lookup_tagged(ids, state, A, ngram=3, need_state=True):
    """带精确标签校验的直接映射槽位表（v5.3DYE2；存 (tag int64, next_token_id int32)，状态全模型共享、极小）。
    每次写入 (aw_t: tag=wk_t, val=ids[t])；每次读槽位 aq_t，只有当槽内标签 == qk_t 才算命中，否则返回未命中（零碰撞误报）。
    ids: (B, T) long；state: None 或 (K0 (B,A) int64, V0 (B,A) int32, prev (B,ngram) int64)。
    need_state=False 时跳过表更新（训练期无跨窗携带时零额外表显存，前向读出与 need_state=True 逐位相同）。
    返回 (hit: (B, T) bool, pred_id: (B, T) long (-1=未命中), new_state 或 None)。"""
    B, T = ids.shape
    dev = ids.device
    prev = ids.new_full((B, ngram), -1) if state is None else state[2]
    wk, qk, aw, aq, prev_new = _ngram_keys_slots(ids, prev, A, ngram)
    triu = torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev))
    same = (aw[:, :, None] == aq[:, None, :]) & triu
    in_win = same.any(1)
    last = (T - 1 - same.flip(1).to(torch.int64).argmax(1)).clamp(min=0)
    win_tag = wk.gather(1, last)
    win_val = ids.gather(1, last)
    if state is None:
        hit = in_win & (win_tag == qk)
        pred_id = torch.where(hit, win_val, ids.new_full((), -1))
    else:
        K0, V0, _ = state
        cur_tag = torch.where(in_win, win_tag, K0.gather(1, aq))
        cur_val = torch.where(in_win, win_val, V0.gather(1, aq).long())
        hit = (cur_tag == qk)
        pred_id = torch.where(hit, cur_val, ids.new_full((), -1))
    if not need_state:
        return hit, pred_id, None
    idx = torch.full((B, A), -1, dtype=torch.long, device=dev)
    idx.scatter_reduce_(1, aw, torch.arange(T, device=dev)[None].expand(B, -1), reduce='amax', include_self=True)
    has_w = idx >= 0
    idx_c = idx.clamp(min=0)
    if state is None:
        K1 = torch.where(has_w, wk.gather(1, idx_c), ids.new_full((B, A), -1))
        V1 = torch.where(has_w, ids.gather(1, idx_c).to(torch.int32), torch.full((B, A), -1, dtype=torch.int32, device=dev))
    else:
        K1 = torch.where(has_w, wk.gather(1, idx_c), state[0])
        V1 = torch.where(has_w, ids.gather(1, idx_c).to(torch.int32), state[1])
    return hit, pred_id, (K1, V1, prev_new)


def slot_lookup_tagged_naive(ids, state, A, ngram=3):
    """参考实现：带标签直接映射表的逐位置循环。返回 (hit, pred_id, (K1, V1, prev_new))。"""
    B, T = ids.shape
    dev = ids.device
    if state is None:
        K = torch.full((B, A), -1, dtype=torch.long, device=dev)
        V = torch.full((B, A), -1, dtype=torch.int32, device=dev)
        prev = torch.full((B, ngram), -1, dtype=torch.long, device=dev)
    else:
        K, V, prev = state[0].clone(), state[1].clone(), state[2].clone()
    hit = torch.zeros((B, T), dtype=torch.bool, device=dev)
    pred_id = torch.full((B, T), -1, dtype=torch.long, device=dev)
    prev_out = torch.full((B, ngram), -1, dtype=torch.long, device=dev)
    for b in range(B):
        q = [int(prev[b, i]) for i in range(ngram)]   # q[0]=p1, q[1]=p2, (q[2]=p3)
        for t in range(T):
            cur = int(ids[b, t])
            if ngram == 2:
                a1, a2, a0 = q[1] + 1, q[0] + 1, cur + 1
                wk, qk = (a1 << 15) | a2, (a2 << 15) | a0
                aw, aq = (a1 * 2654435761 + a2 * 40503) % A, (a2 * 2654435761 + a0 * 40503) % A
                q = [cur, q[0]]
            else:
                a3, a2, a1, a0 = q[2] + 1, q[1] + 1, q[0] + 1, cur + 1
                wk, qk = (a3 << 30) | (a2 << 15) | a1, (a2 << 30) | (a1 << 15) | a0
                aw = (a3 * 2654435761 + a2 * 40503 + a1 * 2246822519) % A
                aq = (a2 * 2654435761 + a1 * 40503 + a0 * 2246822519) % A
                q = [cur, q[0], q[1]]
            K[b, aw] = wk
            V[b, aw] = cur
            if int(K[b, aq]) == qk:
                hit[b, t] = True
                pred_id[b, t] = int(V[b, aq])
        for i in range(ngram):
            prev_out[b, i] = q[i]
    return hit, pred_id, (K, V, prev_out)


def causal_match_streak(ids, hit, pred_id, streak_state=None):
    """计算严格因果的「上一步表预测是否命中当前 token」的四步指数加权连击分 streak ∈ [0, 1]。
    位置 t 上，prev_hit[t] = hit[t−1]，prev_pred[t] = pred_id[t−1]，matched[t] = prev_hit[t] & (prev_pred[t] == ids[t])；
    只用 ids[<= t]，绝不泄露未来。streak_state 为 None 或 (last_hit (B,) bool, last_pred (B,) long, last_3m (B, 3) float32)。
    返回 (streak (B, T) float32, new_streak_state)。"""
    B, T = ids.shape
    dev = ids.device
    if streak_state is None:
        ph0 = torch.zeros((B, 1), dtype=torch.bool, device=dev)
        pp0 = torch.full((B, 1), -1, dtype=torch.long, device=dev)
        pm = torch.zeros((B, 3), dtype=torch.float32, device=dev)
    else:
        ph0, pp0, pm = streak_state[0][:, None], streak_state[1][:, None], streak_state[2]
    ph = torch.cat([ph0, hit[:, :-1]], 1)
    pp = torch.cat([pp0, pred_id[:, :-1]], 1)
    m0 = (ph & (pp == ids)).float()
    m_pad = torch.cat([pm, m0], 1)
    streak = (m_pad[:, 3:] + 0.75 * m_pad[:, 2:-1] + 0.5625 * m_pad[:, 1:-2] + 0.421875 * m_pad[:, :-3]) / 2.734375
    return streak, (hit[:, -1], pred_id[:, -1], m_pad[:, -3:])
