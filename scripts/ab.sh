#!/bin/bash
# PR #11639 A/B rerun on the current head. Same workload as the PR's perf claims:
# Wan2.1-T2V-1.3B-Diffusers 1280x720x81, 8 steps, seed 1234, guidance 5.0, flow_shift 5.0,
# CFG parallel 2 x Ulysses 2, VAE patch parallel 4 (tile), --enforce-eager, 4 cards.
# One server per arm; warm-up + 2 timed requests. Run inside the container:
#   docker exec -e TREE=pr11639-ab-head -e FP=lossless chendixu-pr11639ab bash /workspace/chendixu/pr11639/ab.sh
set -u
TREE=${TREE:?}; FP=${FP:-lossless}; STEPS=${STEPS:-8}; PORT=${PORT:-8398}
MODEL=/root/.cache/huggingface/hub/models--Wan-AI--Wan2.1-T2V-1.3B-Diffusers/snapshots/0fad780a534b6463e45facd96134c9f345acfa5b
TAG=${TREE#pr11639-ab-}_${FP}_$(date +%H%M%S)
OUT=/workspace/chendixu/pr11639/ab; mkdir -p $OUT
LOG=$OUT/$TAG.server.log
export PYTHONPATH=/workspace/chendixu/pr11639/probe2:/workspace/chendixu/$TREE
export PR11639_PROBE_OUT=$OUT/$TAG.gather.txt
export VLLM_WORKER_MULTIPROC_METHOD=spawn
cd /workspace/chendixu/$TREE
CMD=(vllm-omni serve "$MODEL" --omni --port $PORT --host 127.0.0.1
    --cfg-parallel-size 2 --ulysses-degree 2
    --vae-patch-parallel-size 4 --vae-parallel-mode tile --vae-fast-path "$FP"
    --flow-shift 5.0 --enforce-eager --enable-diffusion-pipeline-profiler
    --stage-init-timeout 1800 --init-timeout 1800)
{ echo "tag=$TAG tree=$TREE fp=$FP steps=$STEPS"; echo "ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-}"; echo "cmd: ${CMD[*]}"; } > $OUT/$TAG.run.txt
set -m; "${CMD[@]}" > "$LOG" 2>&1 & SRV=$!; set +m
trap 'kill -TERM -$SRV 2>/dev/null; sleep 8; kill -9 -$SRV 2>/dev/null' EXIT
SECONDS=0
until curl -s -o /dev/null --max-time 5 http://127.0.0.1:$PORT/health; do
    kill -0 $SRV 2>/dev/null || { echo "[ab] $TAG server died" | tee -a $OUT/$TAG.run.txt; exit 1; }
    [ $SECONDS -gt 900 ] && { echo "[ab] $TAG start timeout" | tee -a $OUT/$TAG.run.txt; exit 1; }
    sleep 10
done
echo "[ab] server up: $TAG (${SECONDS}s)" | tee -a $OUT/$TAG.run.txt
for run in warmup t1 t2; do
    echo "== $run" >> "$PR11639_PROBE_OUT"
    REQ=(curl --max-time 3000 -sS -D "$OUT/$TAG.$run.headers" -X POST http://127.0.0.1:$PORT/v1/videos/sync
        -F "prompt=Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage."
        -F height=720 -F width=1280 -F num_frames=81 -F num_inference_steps=$STEPS
        -F guidance_scale=5.0 -F seed=1234 -F flow_shift=5.0 -F fps=16 -o "$OUT/$TAG.$run.mp4")
    [ $run = warmup ] && echo "request: ${REQ[*]}" >> $OUT/$TAG.run.txt
    SECONDS=0; "${REQ[@]}"
    echo "[ab] $TAG $run: ${SECONDS}s md5=$(md5sum < "$OUT/$TAG.$run.mp4" | cut -d' ' -f1) $(stat -c %s "$OUT/$TAG.$run.mp4")B $(grep -i '^x-stage-durations' $OUT/$TAG.$run.headers | tr -d '\r')" | tee -a $OUT/$TAG.run.txt
done
