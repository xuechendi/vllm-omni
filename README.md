# vllm-project/vllm-omni#11639: A/B raw records (PR head 2eaf3880c vs main a8c368c6d)

These records back the perf claim and the byte-identical-output claim in the PR. This branch is only an artifact store; it is not meant to be merged.

- **Trees:**
  - base: `a8c368c6d` (origin/main, the PR's merge-base)
  - head: `2eaf3880c` (PR head)
- **Hardware and software:** 4x Intel Arc Pro B70 (cards 4-7, `ZE_AFFINITY_MASK=4,5,6,7`), using the `vllm/vllm-openai-xpu` v0.35.0-based image (torch 2.15.0+xpu, oneccl 2022.1.2, vllm 0.35.0+xpu). The vLLM-Omni source tree is put on `PYTHONPATH`. See `raw/env.txt`.
- **Checkpoint:** `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` at snapshot `0fad780a534b6463e45facd96134c9f345acfa5b`.
- **Workload:** 1280x720, 81 frames, 8 steps, seed 1234, guidance 5.0, flow_shift 5.0, fps 16. The prompt is in `raw/*.run.txt`.
- **Server flags:** `--cfg-parallel-size 2 --ulysses-degree 2 --vae-patch-parallel-size 4 --vae-parallel-mode tile --vae-fast-path {lossless,channels_last} --flow-shift 5.0 --enforce-eager --enable-diffusion-pipeline-profiler`. The exact command lines are in `raw/*.run.txt`.
- **Procedure:** one server per arm; one warm-up request and 2 timed requests. Run order: lossless head, lossless base, channels_last head, channels_last base (`scripts/abrun.sh`, `scripts/ab.sh`).
- **Gather timing:** `scripts/probe_sitecustomize.py` wraps `DistributedVaeExecutor.gather_tensors`. Each call is timed between two `torch.xpu.synchronize()` calls, and the probe logs the receive address and `mem_get_info` (`raw/*.gather.txt`).
- **Decode time:** the `Wan22Pipeline.vae.decode` stage time is read from the `x-stage-durations` response header (`raw/*.headers`).
- **Videos:**
  - `videos/` holds the t1 output of each arm.
  - `raw/mp4_md5.txt` lists all 12 outputs. All 6 lossless files share one md5 (`e96dfe06186ed3089a040a065a8c440e`), and all 6 channels_last files share another (`46c1e1618eebbac54f92e0d19dc876ac`).
