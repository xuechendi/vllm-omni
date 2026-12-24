#!/bin/bash
# PR 12099 A/B on CRI .109: cards 50,54,bc,c0 (xpu-smi 1-4, ZE mask 1,2,3,4; ce excluded after two SIGID 203) pinned to 2300 MHz, restored afterwards.
cd ~/chendixu/pr12099ab
B="0000:50:00.0 0000:54:00.0 0000:bc:00.0 0000:c0:00.0"
declare -A ORIG; for b in $B; do ORIG[$b]=$(cat /sys/bus/pci/drivers/xe/$b/tile0/gt0/freq0/max_freq); done
setf() { local f=/sys/bus/pci/drivers/xe/$1/tile0/gt0/freq0 v=$2; if [ $v -gt $(cat $f/max_freq) ]; then echo $v | sudo -n tee $f/max_freq >/dev/null; echo $v | sudo -n tee $f/min_freq >/dev/null; else echo $v | sudo -n tee $f/min_freq >/dev/null; echo $v | sudo -n tee $f/max_freq >/dev/null; fi; }
clk() { for b in $B; do f=/sys/bus/pci/drivers/xe/$b/tile0/gt0/freq0; echo -n "$b:$(cat $f/min_freq)/$(cat $f/max_freq) "; done; }
restore() { for b in $B; do setf $b ${ORIG[$b]}; done; echo "restored clocks: $(clk)" >> out/progress.txt; }
trap restore EXIT
mkdir -p out; since=$(date "+%F %T")
for b in $B; do setf $b 2300; done
echo "pinned clocks: $(clk)" >> out/progress.txt
cat > configs_fold.txt <<'EOC'
fold_ll|/work/dk_conv3d/site:/work/fold|--vae-tile-per-rank|
fold_ll_conv3d|/work/dk_conv3d/site:/work/fold|--vae-tile-per-rank|VLLM_OMNI_XPU_DEEPKLOX_CONV3D=1
fold_cl|/work/dk_conv3d/site:/work/fold|--vae-tile-per-rank --vae-fast-path channels_last|
fold_cl_conv3d|/work/dk_conv3d/site:/work/fold|--vae-tile-per-rank --vae-fast-path channels_last|VLLM_OMNI_XPU_DEEPKLOX_CONV3D=1
EOC
export C=chendixu-pr12099ab HW=$HOME/chendixu/pr12099ab CW=/work PORT=8099 MODEL=/hf/hub/Wan2.2-T2V-A14B-Diffusers NG=4 \
  PAR="--cfg-parallel-size 2 --ulysses-degree 2" PYEXTRA=/vllm035 \
  SERVE_ENV="ZE_AFFINITY_MASK=1,2,3,4 VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 CCL_ENABLE_SYCL_KERNELS=1 NEOReadDebugKeys=1 LimitBlitterMaxHeight=64 PostBlitCommand=1 VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost" \
  BASE_FLAGS="--boundary-ratio 0.875 --flow-shift 5.0 --disable-multithread-weight-load --stage-init-timeout 1800 --init-timeout 1800 --vae-use-tiling --vae-patch-parallel-size 4 --vae-parallel-mode tile" \
  W=1280 H=720 F=81 STEPS=8 WARM_STEPS=2 NREQ=2 REQ_EXTRA="-F guidance_scale_2=3.0" CONFIGS=configs_fold.txt \
  MEMCMD='for d in 1 2 3 4; do xpu-smi stats -d $d | grep -m1 "GPU Memory Used" | grep -oE "[0-9]+ *\|? *$" | tr -dc 0-9; echo; done'
bash ab_drive.sh
echo "SIGID since start: $(sudo -n journalctl -k --since "$since" --no-pager | grep -cE 'SIGID=20[0-9]|wedged|DEVICE_LOST')" >> out/progress.txt
