# vllm-project/vllm-omni#12099: A/B raw records and videos

This branch only stores the artifacts for the perf, quality and byte-identity claims in the PR. It is not meant to be merged.

## Common setup

- **Topology:** every run uses 4 cards: `--cfg-parallel-size 2 --ulysses-degree 2 --num-gpus 4 --vae-use-tiling --vae-patch-parallel-size 4 --vae-parallel-mode tile`, plus the per-arm flags in `configs*.txt` (`tag|PYTHONPATH|extra flags|extra env`).
- **Requests:** seed 42, guidance 4.0, fps 16, 8 steps, and the prompt in `ab_drive.sh`.
- **Procedure:** one server per arm, a 2-step warm-up request, then the timed requests.
- **Driver:** `ab_drive.sh`, started by the `run_*.sh` wrappers. The wrappers hold the exact server command and environment.
- **Records:** each `results.csv` row is `tag,req,steps,http,e2e_s,vae_decode_s,diffuse_s,mem_max_mib,mem_sum_mib,md5`. `vae_decode_s` is `Pipeline.vae.decode` from `--enable-diffusion-pipeline-profiler`, `e2e_s` is the client curl time, and `md5` is the first 12 hex digits of the output mp4's md5.
- **Videos:** `<arm>/timed1.mp4` is the first timed output of each arm. `mp4_md5.txt` lists the full md5 of every video.
- **Logs:** `<arm>/server.log.gz` is the server log of each arm.

## Directories

| Directory | Platform | Model, shape | Trees |
| --- | --- | --- | --- |
| `cri/out_ab1` | Intel CRI, 4x 0x674c pinned to 2300 MHz | Wan2.2-T2V-A14B, 1280x720x81 | main `b0bed2c8a`; PR `8c5e343c0` (before the kernel commits) with defaults, `--vae-tile-per-rank`, `crop`; un-tiled reference |
| `cri/out_fold_dk`, `cri/out_fold_dk_r1` | same | same | folded tree (pre-rebase), lossless and `channels_last`, with conv3d off and on. `fold_cl_conv3d_fail1` is the run that lost a card in the DiT (see the PR body). |
| `cri/out_fix5`, `cri/out_fix6` | same | same | head `20b927161` (main `38e2c1ca6` + PR), per-rank, conv3d on (lossless, `channels_last`) and off (lossless) |
| `b200/out` | NVIDIA B200, 4x | Wan2.1-T2V-1.3B, 1280x720x81 | main `b0bed2c8a`, PR `8c5e343c0`; un-tiled reference |
| `b70/out_r4_480p33` | Intel Arc Pro B70, 4x 32 GB | Wan2.1-T2V-1.3B, 832x480x33 | main, PR; un-tiled reference |
| `b70/out_r3_720p33` | same | 1280x720x33 | main, PR without #11639 (memory grows each request; records only) |
| `b70/out_cp_720p33` | same | 1280x720x33 | main and PR, each with #11639's `2782fb1f0` applied (test-only) |
| `b70/out_fold_720p33` | same | 1280x720x33 | folded tree + `2782fb1f0`: defaults, and per-rank with `VLLM_OMNI_XPU_DEEPKLOX_CONV3D=1` (falls back on Xe2) |

## Notes

- On CRI, DeepKLOX conv3d came from a conv3d-only build of intel/DeepKLOX (`DEEPKLOX_ENABLED_KERNELS=conv3d`) on `PYTHONPATH`. The image's deepklox 0.1.0 lacks the conv3d ops.
- The CRI output md5 at `20b927161` (`12272ad7d324`) differs from the pre-rebase fold (`b26c8f741efc`), because main moved between the two trees. Within each tree, conv3d off and on give the same bytes at the lossless level.
