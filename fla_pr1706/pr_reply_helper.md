Fixed in 13ff1e0. I kept the 1e31 cold start and changed `assert_close_double` instead: it now keeps the contract of `assert_close` and takes the RMS ratio after scaling both tensors by the largest reference magnitude, so no square can overflow regardless of whether the device has float64 compute.

I do not have an Ascend board, so I emulated the condition on an RTX 4090 D: for the same `dv` gradient (max |dv| = 1.8e31) the previous arithmetic forced to float32 gives `ratio: nan`, the new arithmetic forced to float32 gives 9.6e-08, and in float64 it gives 5.5e-08 (Triton route: 0.0 in both). With the helper in place the two `T128-huge-cold-start` cases pass on CUDA and on CPU.

If the Ascend run still reports `ratio: nan` for these two cases at 13ff1e0, that would point at something device-specific I cannot see from here — I will follow the CI output.
