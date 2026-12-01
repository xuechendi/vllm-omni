# Artifacts: Wan VAE channels_last on XPU (Qwen-Image-2.1)

Evidence for the vllm-omni PR "[Hardware][Intel] Wan VAE channels_last: faster XPU decode for Qwen-Image-2.1".

| directory | device | vllm-omni revision | ablation |
| --- | --- | --- | --- |
| `b70_base` | Intel Arc Pro B70 | 7680212cd (base) | - |
| `b70_head` | Intel Arc Pro B70 | dde61f86c | - |
| `b70_tail_off` | Intel Arc Pro B70 | dde61f86c | channels-first tail disabled |
| `b70_fusion_off` | Intel Arc Pro B70 | dde61f86c | conv+add fusion disabled |
| `b70_norm_only` | Intel Arc Pro B70 | dde61f86c | tail and fusion disabled |
| `rtx_base` | NVIDIA RTX PRO 6000 Blackwell | 7680212cd (base) | - |
| `rtx_head` | NVIDIA RTX PRO 6000 Blackwell | dde61f86c | - |
| `b70_profile_base` | Intel Arc Pro B70 | 7680212cd (base) | conv-layout micro-benchmark and per-op profile (random weights) |

Each decode directory holds `records.json` (environment pins, every timing sample, peak memory, PSNR/SSIM vs `lossless`
and vs the input, SHA-256 of each raw decoded tensor), the input PNGs and the decoded PNGs (`decoded_<image>_<size>_<level>.png`).
`bench_artifacts.py` produced them: `python bench_artifacts.py <xpu|cuda> <vae dir> <image dir> <out dir> <revision>`,
`ABLATE=tail_off,fusion_off` for the ablations. Weights: `Qwen/Qwen-Image-2.1` `vae/` (snapshot d26bb61231c3), bf16.
