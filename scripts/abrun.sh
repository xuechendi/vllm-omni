#!/bin/bash
# host side: environment record, then both fast paths, PR head first then base (as in the PR body)
OUT=~/chendixu/pr11639/ab; mkdir -p $OUT
{ date -u; hostname; xpu-smi discovery | grep -E "Device Name|Device ID" | head -16
  docker exec chendixu-pr11639ab bash -c "pip list 2>/dev/null | grep -iE '^(torch|vllm|oneccl|intel-cmplr-lib-rt|triton-xpu) '"
  echo "base tree: a8c368c6d (origin/main, merge-base of the PR)"; echo "head tree: 2eaf3880c (PR head)"
  echo "checkpoint: Wan-AI/Wan2.1-T2V-1.3B-Diffusers snapshot 0fad780a534b6463e45facd96134c9f345acfa5b"; } > $OUT/env.txt 2>&1
for fp in lossless channels_last; do for t in head base; do
  docker exec -e TREE=pr11639-ab-$t -e FP=$fp chendixu-pr11639ab bash /workspace/chendixu/pr11639/ab.sh
done; done
echo AB_DONE
