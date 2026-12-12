Fixed in 9e1d72f — and thank you, this one was ours to miss: every run of this file we did was on NVIDIA, where the varlen cases take the Triton route, so the fallback's packed path was never executed with a packed batch.

- `chunk.py`: the last chunk of a sequence now stops at `bounds[i + 1]`.
- `test_chunk_varlen` now runs through both `chunk_decay_max_scan` and `torch_decay_max_scan`, so CUDA runners exercise the fallback's packed path as well; the case list keeps `cu_seqlens=[0, 40, 63]` from your reproducer.

Reproduced on CPU before the fix (`RuntimeError: shape '[1, 63, 4, 2]' is invalid for input of size 688`); after it the reproducer matches `naive_decay_max_scan` to 1e-7. The same CPU selection of the file went from 3 failed / 13 passed to 19 passed (without `test_chunk_large` and `test_fused_recurrent`).
