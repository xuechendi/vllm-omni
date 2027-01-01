# vllm-project/vllm-omni#13514 test, microbenchmark, and e2e video+audio artifacts

This orphan branch holds verification evidence only; it contains no source code.

- **Base:** `5fc612b97b3325c03ff626e102e6ac5719c8427a` (`origin/main`)
- **Head:** `ed67a075468c23390e8f58c1df525b72e703ba8e` (`chendi/xpu-fused-qk-norm-rope`)
- **Hardware:** Intel Arc Pro B70 Graphics (`aicf-jf-cicd-14`, 1x B70 for pytest/kernel A/B; 8x B70 for MiniMax-H3 FL2VA `t2va` e2e)
- **Stack:** `chendixu/vllm-omni-xpu:v036main` (`vllm 0.36.0`, `torch 2.15.0+xpu`, `triton 3.9.0+xpu`, Python 3.14.11)

## Contents

- `ut/pytest_cpu_and_b70_xpu_ed67a0754.txt`: raw `pytest -v -rA` output at `ed67a0754` for both the CPU-only container lane (`38 passed, 0 skipped`) and the B70 XPU 1-card PR lane (`14 passed, 0 skipped`, covering `test_fused_qk_norm_rope_matches_bf16_reference` and `test_token_path_matches_per_tensor_kernel` across `bf16` and `fp32` RoPE tables).
- `bench/b70_kernel_ab_ed67a0754.txt` and `bench/b70_kernel_ab_ed67a0754.json`: single-card B70 kernel A/B microbenchmark (`5fc612b97` vs `ed67a0754`, `warmup=50, repeats=100`, 32-call pipelined burst and 1-call host-synchronized modes) on MiniMax-H3 shapes (`1992x56`, `8592x56`, `8592x(56,7)`, `head_dim=128`, `rotary_dim=96`, `bf16`).
- `e2e/`: playable H.264 + AAC (`32000 Hz`, 2ch stereo, `124` frames, `24` fps, `5.167 s` video / `5.175 s` container) `warm.mp4` outputs, per-stage timings (`stages.txt`, `results.txt`, `ffprobe_and_stage_timings.json`), and LPIPS/PSNR/STFT metrics (`pairs_*.json`) from 8x Intel Arc Pro B70 MiniMax-H3 FL2VA `t2va` runs:
  - `e2e/tp4ring2/1248x768/{pr_clean,pr_eager,pr_fp32}/warm.mp4`: same-tree ablation isolating fused Triton Q/K RMSNorm + RoPE (`pr_clean`, `352.17 s` `Pipeline.diffuse`) vs unfused bf16 chain (`pr_eager`, `361.91 s`) vs fp32 Q/K reference (`pr_fp32`, `370.55 s`).
  - `e2e/tp8/864x480/{mainA,mainB,pr}/warm.mp4` and `e2e/tp8/1248x768/{mainA,mainB,pr}/warm.mp4`: TP8 (`ring=1, usp=1`) 8x B70 outputs.
