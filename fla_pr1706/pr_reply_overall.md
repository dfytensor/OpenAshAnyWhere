Pushed two commits that address the blockers of the last three review rounds (2026-12-11 18:00, 2026-12-12 07:32 and 09:30 UTC+8); the Triton kernels are unchanged.

- 9e1d72f — `torch_decay_max_scan` sliced `xf[ck:ck + CHUNK]` without clamping to the sequence end, so a packed sequence whose length is not a multiple of 128 read into the next sequence (`RuntimeError` in the final `view`, and a final state taken from a token past the boundary). The last chunk now stops at `bounds[i + 1]`, and `test_chunk_varlen` is parametrized over both entry points so the fallback's packed path is covered on CUDA runners too.
- 13ff1e0 — `assert_close_double` squared gradients of ~1e31 before taking the ratio, which overflows float32 on a device without float64 compute. It now scales both tensors by the largest reference magnitude first and otherwise keeps the contract of `assert_close`; the 1e31 cold start is unchanged.

Validation on this machine (RTX 4090 D, `FLA_CI_ENV=0`):
- CUDA, full file at 13ff1e0: **22 passed** (19 before; the three new cases are the `torch_decay_max_scan` varlen ones).
- CPU (`CUDA_VISIBLE_DEVICES=''`, without `test_chunk_large` and `test_fused_recurrent`): 3 failed / 13 passed at e39a757 → **19 passed** at 13ff1e0.
- The fallback bug reproduced on CPU at e39a757 (`RuntimeError: shape '[1, 63, 4, 2]' is invalid for input of size 688`) and the helper overflow reproduced in float32 arithmetic (`ratio: nan`); both are gone.
- `ruff check --no-cache` and `git diff --check` are clean.

I cannot run on Ascend or H100 from here, so the accelerator CI on 13ff1e0 is the check I am waiting for.
