## Summary

Adds `fla/ops/decay_max_scan/`, an operator for the input-dependent decay running-max scan `e_t = max(x_t, g_t * e_{t-1})` with `g_t = exp(-softplus(x_t * v_d + b_d))`. Unlike cummax the state can decrease, because the gate forgets the running peak, while the decay-weighted maximum is still retrieved exactly. Design discussion: #1705.

`chunk_decay_max_scan` covers training and prefill on dense and packed (`cu_seqlens`) batches, and `fused_recurrent_decay_max_scan` the single-token update. The recurrent state is one scalar per lane, so decoding is O(1) in the sequence length; training still saves the `[B, T, D, H]` inputs and outputs for the backward pass.

Revision e39a757 addresses the static review of Dec 10, which was reported on bc187bf0: initial-state gradients for `T != D`, the no-decay backward, int64 addressing, one contract across the dense, packed and fallback routes, a carry composition that is linear in `T`, and a chunk-parallel backward.

Revisions 9e1d72f and 13ff1e0 address the follow-up automated reviews of Dec 11-12: the torch fallback's packed chunks are clamped to the sequence boundaries, and the huge-cold-start comparisons take their ratio after scaling. Neither touches the Triton kernels.

## Test plan

All runs below: RTX 4090 D, WSL2, torch 2.11.0+cu128, triton 3.6.0, `FLA_CI_ENV=0`.

`FLA_CI_ENV=0 pytest tests/ops/test_decay_max_scan.py` at 13ff1e0: **22 passed, 0 failed, 0 skipped** (19 at e39a757; the three new cases run `test_chunk_varlen` through the torch fallback as well). Every case compares against `naive_decay_max_scan` with the existing 0.006 threshold.

| Test                        | Cases | What it checks                                                                                                                                                                                      |
|-----------------------------|-------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `test_chunk`                | 7     | Dense outputs, final state and `dx` / `dv` / `db` / `dh0`, with and without decay and initial state, fp32 / fp16 / bf16, `T` of 63, 129, 200, 500 and 1000 (`T != D` with a state).                 |
| `test_chunk_varlen`         | 6     | The same three packed batches through both `chunk_decay_max_scan` and `torch_decay_max_scan`, so the fallback's packed path runs on every runner: `final_state`, `dx`, `dv`, `db`, `dh0`.           |
| `test_chunk_boundaries`     | 5     | A decayed cold start, a saturated gate (`g = 1e-4`) and a `1e31` cold start, with finite outputs and gradients; the fallback and the Triton route.                                                  |
| `test_chunk_invalid_inputs` | 1     | `decay_v` without `decay_b`, `B != 1` with `cu_seqlens`, offsets that do not start at 0, do not increase strictly or do not end at `T`, a wrong number of states, a multi-token single-step update. |
| `test_chunk_large`          | 1     | Forward over 2.21e9 elements, where token offsets exceed int32 (16.7 GiB peak; skipped below 20 GB of free memory).                                                                                 |
| `test_fused_recurrent`      | 2     | 50 decoding steps against the reference, with gradients through the unrolled recurrence.                                                                                                            |

Before the fix, the same file on bc187bf0 gives **11 failed, 7 passed** with `test_chunk_large` deselected: the no-decay backward (`NoneType` pointer), the `T != D` state gradient (`1000` vs `64`), the three varlen cases (state shape), `decay_v` without `decay_b` (`AttributeError`), the clamped decay product (`o ratio 140.7`), the saturated-gate case, and NaN first-step gradients of the single-step update. `test_chunk_large` fails on bc187bf0 with an illegal memory access; it was run separately because that error poisons the CUDA context.

At e39a757 the fallback's packed path still had two gaps that the NVIDIA runs could not see; the automated reviews of Dec 11-12 reported them from Ascend A2 and CPU. `torch_decay_max_scan` sliced `xf[ck:ck + CHUNK]` without clamping to the sequence end, so a packed sequence whose length is not a multiple of 128 read into the next sequence (`RuntimeError` in the final `view`; reproduced on CPU with `x[1, 63, 4, 2]` and `cu_seqlens=[0, 40, 63]`). `assert_close_double` squared gradients of ~1e31 before taking the ratio, which overflows float32 on a device without float64 compute (`ratio: nan`). 9e1d72f clamps the chunk end; 13ff1e0 takes the ratio after scaling and otherwise keeps the contract of `assert_close`. On CPU (`CUDA_VISIBLE_DEVICES=''`, without `test_chunk_large` and `test_fused_recurrent`) the file went from **3 failed, 13 passed** to **19 passed**. I have no Ascend board: the overflow was reproduced on this GPU by forcing the helper's arithmetic to float32 (`ratio: nan`; 9.6e-08 with the new helper), so the accelerator CI on 13ff1e0 is the check that is still outstanding.

Dependent tests, from `python scripts/find_dependent_tests.py` on the changed files: `tests/ops/test_decay_max_scan.py`, `tests/benchmarks/test_graph_benchmark.py`, `tests/ops/test_cyfa.py`, `tests/ops/test_gka.py`, `tests/ops/test_simple_gla.py`.

- Passed: `tests/benchmarks/test_graph_benchmark.py` (15 passed).
- Not run to completion: `test_cyfa.py` was stopped after 60 minutes at 9 passed, 0 failed (about 13 minutes per numerical case on this machine); `test_gka.py` and `test_simple_gla.py` were not run. These three files do not call the operator. They are listed because they import symbols re-exported by `fla/ops/__init__.py`, which gained two exports; all three import and collect (216 tests).
- Lint: ruff 0.14.10 and autopep8 2.3.2 on the changed files report nothing. On 13ff1e0 `ruff check --no-cache` (0.17.4) and `git diff --check` are clean; autopep8 was not re-run for the two follow-up commits. `pre-commit` itself was not run.

## Benchmark / NCU

RTX 4090 D, torch 2.11.0+cu128, triton 3.6.0. Candidate e39a757 (9e1d72f and 13ff1e0 change neither kernel, so these numbers still apply), baseline bc187bf0 exported with `git archive`. Timing: CUDA events around 20 back-to-back calls, minimum over 5 reps after warm-up. Peak memory: `torch.cuda.max_memory_allocated()` around one call, excluding the inputs. The GPU is shared with a desktop session, so the minimum is reported. "torch" is the same-head fallback (`chunk.TRITON_BACKEND = False`). On bc187bf0 packed batches had no Triton path, so their baseline is that tree's torch fallback. NCU: not run.

| Workload (B, T, H, D; dtype; mode)                 | Before (ms) | After (ms) | Change | Peak MB before → after | torch (ms) |
|----------------------------------------------------|-------------|------------|--------|------------------------|------------|
| `<4, 2048, 16, 128; bf16; dense>` fwd              | 1.117       | 0.239      | 4.7x   | 162 → 98               | 18.71      |
| `<4, 2048, 16, 128; bf16; dense>` fwd+bwd          | 8.431       | 1.166      | 7.2x   | 1184 → 290             | 88.68      |
| `<8, 1024, 8, 64; bf16; dense>` fwd                | 0.346       | 0.250      | 1.4x   | 41 → 24                | 9.51       |
| `<8, 1024, 8, 64; bf16; dense>` fwd+bwd            | 2.241       | 1.358      | 1.7x   | 304 → 73               | 48.94      |
| `<8, 2048, 8, 96; fp32; dense>` fwd                | 0.711       | 0.262      | 2.7x   | 98 → 49                | 18.07      |
| `<8, 2048, 8, 96; fp32; dense>` fwd+bwd            | 5.773       | 1.527      | 3.8x   | 806 → 194              | 91.42      |
| `<4, 4096, 64, 128; bf16; dense>` fwd              | 11.15       | 1.685      | 6.6x   | 1296 → 780             | 41.29      |
| `<4, 4096, 64, 128; bf16; dense>` fwd+bwd          | 111.98      | 7.878      | 14.2x  | 9472 → 2320            | 334.25     |
| `<1, 8192, 96, 128; bf16; dense>` fwd              | 8.940       | 1.272      | 7.0x   | 972 → 585              | 69.85      |
| `<1, 8192, 96, 128; bf16; dense>` fwd+bwd          | 101.06      | 5.951      | 17.0x  | 7104 → 1740            | 490.02     |
| `<2, 8192, 16, 128; bf16; dense>` fwd              | 2.364       | 0.394      | 6.0x   | 324 → 195              | 72.41      |
| `<2, 8192, 16, 128; bf16; dense>` fwd+bwd          | 21.93       | 2.008      | 10.9x  | 2368 → 580             | 355.18     |
| `<1, 16384, 16, 128; bf16; dense>` fwd             | 2.702       | 0.394      | 6.9x   | 324 → 195              | 139.22     |
| `<1, 16384, 16, 128; bf16; dense>` fwd+bwd         | 26.52       | 2.026      | 13.1x  | 2368 → 580             | 697.39     |
| `<1, 2048, 8, 96; bf16; varlen 4x512>` fwd         | 17.33       | 0.421      | 41x    | 27 → 9                 | 17.90      |
| `<1, 2048, 8, 96; bf16; varlen 4x512>` fwd+bwd     | 108.24      | 1.352      | 80x    | 221 → 27               | 83.54      |
| `<1, 16384, 16, 128; bf16; varlen 8x2048>` fwd     | 161.12      | 1.167      | 138x   | 519 → 195              | 142.68     |
| `<1, 16384, 16, 128; bf16; varlen 8x2048>` fwd+bwd | 894.79      | 2.771      | 323x   | 4949 → 580             | 696.05     |

No workload above is slower than bc187bf0. The unified driver gives, for the per-op default shapes in bf16 (median ms, fwd / fwd+bwd): `B1_T8192_H96_D128` 1.263 / 5.844, `B2_T16384_H16_D128` 0.854 / 4.090, `B4_T2048_H16_D128` 0.212 / 0.933, `B4_T4096_H64_D128` 1.660 / 7.777, `B8_T1024_H8_D64` 0.088 / 1.066, `B8_T2048_H32_D256` 1.650 / 7.993 (`python -m benchmarks.ops.run --op chunk_decay_max_scan --no-base`).

Limitations of these numbers and of the implementation:

- The kernels walk one position per iteration with 256 lanes per program. On large shapes the forward runs at about 80 G element/s, close to this GPU's memory bandwidth; small shapes are dominated by per-call launch overhead (3 launches for a dense forward).
- The packed route validates `cu_seqlens` and prepares the chunk indices, one host synchronization each. Packed latency is therefore noisier than dense: `<1, 16384, 16, 128>` measured 1.17 ms packed vs 0.39 ms dense in this run, and 0.77 ms in an earlier one.
- Not measured: Hopper, Blackwell, AMD and Intel; the backward beyond 2^31 elements (only the forward is exercised there); `torch.compile`.

The operator was trained at 101M params / 488M tokens as one channel of a hybrid model. Model-level comparisons are tracked in #1705 and are outside the scope of this operator PR.

## Breaking changes

None (new operator only). Within this PR, the first revision's contract changed: fallback and varlen outputs are now `x.dtype` instead of float32, `decay_v` without `decay_b` raises `ValueError` instead of failing or being ignored, and packed batches require `B == 1` with one `[D, H]` state per sequence.

## Checklist

- [x] I have read [CONTRIBUTING.md](../CONTRIBUTING.md) and follow its conventions (code style, docstrings, commit prefixes).
- [x] I have read [AGENTS.md](../AGENTS.md) and, where my change matches its scope, the relevant skill under [.agents/skills](../.agents/skills).
- [ ] Dependent tests pass locally or in CI, and new behavior is covered by tests where applicable (tick as N/A for changes with no testable code, e.g. docs-only).
- [x] Kernel changes include same-hardware before/after benchmark numbers, dense + varlen where applicable (tick as N/A when no kernel code changed).
- [ ] This PR is minor/cosmetic-only (typo, formatting, style-only tweaks) — tick only if it is, and justify below.
- [x] I understand this PR exceeds 500 changed lines and have explained its single purpose and why it should stay together below.

The third box is left unticked because `test_cyfa.py`, `test_gka.py` and `test_simple_gla.py` did not run to completion locally; see Test plan.

### Large PR justification

One complete operator: reference, dispatch and torch fallback, Triton forward and backward, single-step update, tests, benchmark registration and docs. The pieces are not independently testable, since the tests compare the kernels against the reference through the dispatch layer, so splitting them would leave the intermediate PRs without a correctness gate. Review order: `naive.py` (semantics), `chunk.py` (contract and fallback), `triton_backend.py` (kernels), `tests/ops/test_decay_max_scan.py`, then the registry and the README.
