# PR #1706 审查回复草稿（未发布）

每条对应一个审查线程的 `comment_id`。发布方式：`gh api repos/fla-org/flash-linear-attention/pulls/1706/comments/<comment_id>/replies -f body=<正文>`。
最后一条「总体回复」发为 PR 普通评论（回应审查正文里的 4 条 Review notes）。

---

## 4870189759 — 必改①：初态梯度双重 permute、-inf 冷启动 NaN

Fixed in e39a757. The backward no longer permutes anything: the gradient of `initial_state` is the one that reaches the first position of each sequence through its state, written by the kernel and cast to `state.dtype`. A missing state is now a real cold start (`e_0 = x_0`) on every route, so there is no `-inf` or `-1e30` sentinel left to multiply with. `test_chunk` and `test_chunk_varlen` have `T != D` cases with an initial state that check `dh0`; on `bc187bf0` they fail with the `1000` vs `64` error, and `test_fused_recurrent` fails with `dx: NaN detected`.

## 4870189780 — 必改②：无衰减反向传入空指针

Fixed. `USE_DECAY` guards the decay loads and stores in both backward kernels, and a missing pair is passed as a pointer that is never read. `test_chunk` has two no-decay cases (fp32 without a state, bf16 with one) that run the backward; both fail on `bc187bf0` with this `NoneType` error.

## 4870189789 — 必改③：1e-30 钳位

Clamp and `-1e30` cold-start sentinel are gone; decay products now underflow to zero. About the example: on `bc187bf0` I could not reproduce `-1.0` for `g = 0.5, x = -5.0`. The last doubling step combines elements 64 positions apart, and `0.5**64 = 5.4e-20` never reaches `1e-30`, so the clamp stays inactive and `max(m, d * s)` returns `m`. The clamp does change results once `g**64 < 1e-30` and the history is large enough for `1e-30 * |x|` to matter: with `g = 0.1` and `x_0 = 1e31`, the tail from `t = 32` comes out as `100 * c` instead of `0.1 * c` (`o ratio 140.7` on the old code). `test_chunk_boundaries` covers that case and a saturated gate (`g = 1e-4`, `T = 500`), on the fallback and on the Triton route.

## 4870189809 — 必改④：各路径契约不一致

Unified in e39a757: outputs are `x.dtype` and final states float32 on every route; `decay_v` and `decay_b` must be given together and anything else raises `ValueError` (`test_chunk_invalid_inputs`); dispatch is `TRITON_BACKEND and IS_NVIDIA and x.is_cuda` behind `except ImportError`; `DecayMaxScanFn` carries `@autocast_custom_fwd` / `@autocast_custom_bwd` in the order the sibling ops use.

## 4870189816 — 必改⑤：varlen 边界与状态约定

Fixed. `cu_seqlens` follows the packed convention: batch size 1, offsets validated to start at 0, increase strictly and end at `T`, and one `[D, H]` state per sequence in `initial_state` and in the returned final state. Packed batches run the Triton backend through the same kernels as dense ones. `test_chunk_varlen` uses monotone offsets (including a one-token sequence) and checks `final_state`, `dx`, `dv`, `db` and `dh0`; on `bc187bf0` all three cases fail on the state shape.

## 4870189833 — 必改⑥：int32 地址溢出

Fixed: program ids, token indices and offsets are cast to `tl.int64` before any multiplication. `test_chunk_large` runs a forward over `16384 * 16896 * 8 = 2.21e9` elements (bf16, 16.7 GiB peak, skipped below 20 GB of free memory). With the cast on the token index removed it fails with an illegal memory access, as it does on `bc187bf0`.

## 4870189842 — 建议⑦：命名与约定

Done: 1D grids unpacked with `unflatten_program_id`, `p_*` / `i_*` / `o_*` / `m_*` / `b_*` names, `T` as the only runtime scalar with `do_not_specialize`, comments above code, cold-start docstrings updated, `shape_D` reused in the registry, README unwrapped, bf16 case added. One point kept as is: `naive_decay_max_scan` is not re-exported from `fla/ops/__init__.py`, because the sibling ops don't re-export their `naive_*` references there either. It stays importable from `fla.ops.decay_max_scan` and `fla.ops.decay_max_scan.naive`.

## 4870189852 — 建议⑧：从未被读取的 idx / cs 缓冲

Removed together with the owner tracking. A forward now writes only the float32 outputs, their `x.dtype` copy when the input is not float32, the chunk carries and the final states.

## 4870189865 — 建议⑨：反向显存与串行网格

Reworked: the backward is the same three-pass structure as the forward (per-chunk reverse scan, one sequential sweep per sequence, one program per chunk for the gradients) and recomputes its coefficients in-kernel. Its full-size buffers are the gradient of `x` and the two per-position sums that are reduced into `dv` / `db`. `fwdbwd` latency and peak memory are in the description table; for `<4, 4096, 64, 128>` bf16 that is 112.0 to 7.9 ms and 9.5 to 2.3 GB.

## 4870189879 — 建议⑩：跨块合成是块数的平方

Fixed: the carries are composed once per sequence in a sequential sweep over `T / 128` chunks, and each chunk program then reads its incoming state. `T = 8192` and `T = 16384` are in the table: `<2, 8192, 16, 128>` forward 2.36 to 0.39 ms, `<1, 16384, 16, 128>` forward 2.70 to 0.39 ms and forward+backward 26.5 to 2.0 ms.

## 总体回复（PR 评论，对应审查正文里的 4 条 Review notes）

Thanks. The six required findings are fixed in e39a757, and each has a case in `tests/ops/test_decay_max_scan.py` that fails on `bc187bf0` and passes now (11 failed / 7 passed before, 19 passed after). On the notes in the review body:

- Coalescing on the `H = 64` / `H = 96` default shapes: lanes are flattened, so `<4, 4096, 64, 128>` forward went from 11.2 to 1.7 ms and `<1, 8192, 96, 128>` from 8.9 to 1.3 ms.
- Registry: `shape_D` is reused, and `decay_v` / `decay_b` are float32 scaled by 0.05 like the tests. `--base` stays empty for a new op, so the description compares against the same-head torch fallback and against the previous revision.
- Packed batches now take the Triton kernels: `4x512` in `T = 2048` forward 17.3 to 0.42 ms, `8x2048` in `T = 16384` forward+backward 895 to 2.8 ms. The old 12.4 ms was the torch fallback and is no longer reported.
- README now says O(1) applies to single-step decoding with a `[B, D, H]` state, and that training saves `[B, T, D, H]` activations. The forward-only throughput figures were dropped from it.

Remaining gaps are listed in the description: the backward is not exercised beyond 2^31 elements, only Ada was available locally, and the kernels are one-position-per-iteration loops.
