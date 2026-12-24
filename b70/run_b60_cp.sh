#!/bin/bash
# PR 12099 A/B on US B60 node (.114, 8x Arc Pro B70): user share cards 0-3, before the 12:00 PRC CI window.
cd ~/chendixu/pr12099ab; mkdir -p out
cat > configs_cp.txt <<'EOC'
main_cp|/work/main_cp|
pr_off_cp|/work/pr_cp|
pr_perrank_cp|/work/pr_cp|--vae-tile-per-rank
pr_crop_cp|/work/pr_cp|--vae-parallel-mode crop
EOC
export C=chendixu-pr12099ab HW=$HOME/chendixu/pr12099ab CW=/work PORT=8099 \
  MODEL=/hf/hub/models--Wan-AI--Wan2.1-T2V-1.3B-Diffusers/snapshots/0fad780a534b6463e45facd96134c9f345acfa5b NG=4 \
  PAR="--cfg-parallel-size 2 --ulysses-degree 2" PYEXTRA= \
  SERVE_ENV="VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost" \
  BASE_FLAGS="--flow-shift 5.0 --stage-init-timeout 1800 --init-timeout 1800 --vae-use-tiling --vae-patch-parallel-size 4 --vae-parallel-mode tile" \
  W=1280 H=720 F=33 STEPS=8 WARM_STEPS=2 NREQ=5 REQ_EXTRA= CONFIGS=configs_cp.txt \
  MEMCMD='for d in 0 1 2 3; do xpu-smi stats -d $d | grep -m1 "GPU Memory Used" | grep -oE "[0-9]+ *\|? *$" | tr -dc 0-9; echo; done'
bash ab_drive.sh
