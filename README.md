# vllm-project/vllm-omni#10583 e2e A/B artifacts

This branch holds evidence only; it contains no source code.

- **Base:** 1a1507ae92b1c9655242978b50d95244d676ec63.
- **Head:** 28a6e52e02ab7640b05fdfd04dc453e66e5bdbe3.
- **Hardware and settings:** Intel CRI (.109), 4 cards (`0000:50:00.0`, `0000:54:00.0`, `0000:bc:00.0`, `0000:c0:00.0`) pinned at 2300 MHz during measurement and restored to 2500 MHz on exit, `--quantization mxfp8`, `--enforce-eager`, cfg 2 x ulysses 2.
- **Stack:** torch 2.16.0+xpu, vllm-xpu-kernels 0.1.19.dev20261222, deepklox 0.1.0, vLLM v0.36.0 + vllm#75209 + vllm#78645 (`0.36.1.dev2+g9049c59d9`).

Contents:
- `t2v/`: Wan2.2-T2V-A14B, 1280x720x81, 8 steps, seed 42, eager. Playable MP4 videos from `base`, `head` (`28a6e52e0`), and `base2`, frame strips (`base_frames.png`, `head_frames.png`), `e2e_results.csv`, and `e2e_progress.txt` (with fusion active log lines and clock restoration).
- `s2v/`: Wan2.2-S2V-14B, 832x480, `num_frames=81` (78 output frames with audio), 8 steps, seed 42, eager. Playable MP4 videos from `base`, `head` (`28a6e52e0`), and `base2`, frame strips (`s2v_base_frames.png`, `s2v_head_frames.png`), `s2v_progress.txt`, and `s2v_timings.txt` (pipeline-profiler timings across all 4 ranks).
- `ut/`: raw `pytest -rA` output of the enabled-XPU unit tests at `28a6e52e0` (`ut_enabled_xpu_28a6e52e0.txt`: 64 passed, 0 skipped, 0 failed), plus earlier `c3fb90e80` and `a72b52b03` logs.
