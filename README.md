# vllm-project/vllm-omni#10583 e2e A/B artifacts

This branch holds evidence only; it contains no source code.

- **Base:** 1a1507ae92b1c9655242978b50d95244d676ec63.
- **Head:** c3fb90e80638c3c3a79e238cfac031c33ccc0aae. Its runtime code is identical to a72b52b03c347ce3526c8f36ec7d93670c252d5f.
- **Hardware and settings:** Intel CRI, 4 cards at 2300 MHz, `--quantization mxfp8`, `--enforce-eager`, cfg 2 x ulysses 2.
- **Stack:** torch 2.16.0+xpu, vllm-xpu-kernels 0.1.19.dev20261222, deepklox 0.1.0, vLLM v0.36.0 + vllm#75209 + vllm#78645.

Contents:
- `t2v/`: Wan2.2-T2V-A14B, 1280x720x81, 8 steps, seed 42. The videos from base, head and base2 (a second base run), frame strips, `e2e_results.csv` (columns: tag, req, steps, http, e2e_s, vae_decode_s, diffuse_s, mem_max_mib, mem_sum_mib, md5), and `e2e_progress.txt` (the run log with the fusion log lines).
- `s2v/`: Wan2.2-S2V-14B, 832x480, num_frames 81 (78 output frames), 8 steps, seed 42. The videos from base, head and base2, frame strips, `s2v_progress.txt` (generation time, peak memory, md5 and fusion log lines) and `s2v_timings.txt` (pipeline-profiler timings for all 4 ranks).
- `ut/`: raw `pytest -rA` output of the enabled-XPU unit tests at a72b52b03 (33 passed, 1 skipped) and at c3fb90e80 (37 passed, 1 skipped).
