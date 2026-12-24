#!/bin/bash
# PR 12099 A/B on sc09super22-b200 (8x B200): GPUs 4,5,6,7 (5 = assigned card), container cxue_pr12099ab sees them as 0-3.
cd /tmp/cxue_omni/pr12099ab; mkdir -p out
cat > configs.txt <<'EOC'
main|/work/main|
pr_off|/work/pr|
pr_perrank|/work/pr|--vae-tile-per-rank
pr_crop|/work/pr|--vae-parallel-mode crop
EOC
export C=cxue_pr12099ab HW=/tmp/cxue_omni/pr12099ab CW=/work PORT=8099 \
  MODEL=/hf/hub/models--Wan-AI--Wan2.1-T2V-1.3B-Diffusers/snapshots/0fad780a534b6463e45facd96134c9f345acfa5b NG=4 \
  PAR="--cfg-parallel-size 2 --ulysses-degree 2" PYEXTRA= \
  SERVE_ENV="VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200 no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1" \
  BASE_FLAGS="--flow-shift 5.0 --stage-init-timeout 1800 --init-timeout 1800 --vae-use-tiling --vae-patch-parallel-size 4 --vae-parallel-mode tile" \
  W=1280 H=720 F=81 STEPS=8 WARM_STEPS=2 NREQ=3 REQ_EXTRA= CONFIGS=configs.txt \
  MEMCMD='nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 4,5,6,7'
bash ab_drive.sh
