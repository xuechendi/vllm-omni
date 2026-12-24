#!/bin/bash
# Host-side A/B driver for vllm-omni PR 12099 (Wan distributed VAE decode).
# One server per config inside container $C (restarted between configs), requests from the host.
# Env: C (container), HW (host work dir, mounted at CW in the container), CW, PORT, MODEL, NG (cards),
#      PAR (DiT parallel flags), SERVE_ENV (exported in the container), PYEXTRA (appended to PYTHONPATH),
#      BASE_FLAGS, W H F STEPS WARM_STEPS NREQ, MEMCMD (host command printing per-card used MiB, one per line),
#      REQ_EXTRA (extra -F fields), CONFIGS (file with lines tag|src dir in container|extra flags).
set -u
OUT=$HW/out; mkdir -p "$OUT"
P=$OUT/progress.txt
RES=$OUT/results.csv
[ -f "$RES" ] || echo "tag,req,steps,http,e2e_s,vae_decode_s,diffuse_s,mem_max_mib,mem_sum_mib,md5" > "$RES"
URL=http://127.0.0.1:$PORT/v1/videos/sync
PROMPT='Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.'
log() { echo "$(date -u +%FT%T) $*" | tee -a "$P"; }
maxof() { awk 'BEGIN{m=""} {if(m==""||$1>m)m=$1} END{print m}'; }
mem() { eval "$MEMCMD" 2>/dev/null | awk '{s+=$1; if($1>m)m=$1} END{printf "%d,%d", m, s}'; }
request() {  # request <tag> <name> <steps>
  local tag=$1 name=$2 steps=$3 d=$OUT/$1 lines code t dec dif md
  lines=$(wc -l < "$d/server.log")
  read -r code t < <(curl -sS --noproxy '*' --max-time 7200 -X POST "$URL" -F "prompt=$PROMPT" -F width=$W -F height=$H \
      -F num_frames=$F -F fps=16 -F num_inference_steps=$steps -F seed=42 -F guidance_scale=4.0 ${REQ_EXTRA:-} \
      -o "$d/$name.mp4" -w '%{http_code} %{time_total}')
  sleep 5
  dec=$(tail -n +"$lines" "$d/server.log" | grep -aoE 'vae\.decode took [0-9.]+' | awk '{print $3}' | maxof)
  dif=$(tail -n +"$lines" "$d/server.log" | grep -aoE '\.diffuse took [0-9.]+' | awk '{print $3}' | maxof)
  md=$(md5sum "$d/$name.mp4" | cut -c1-12)
  echo "$tag,$name,$steps,$code,$t,$dec,$dif,$(mem),$md" | tee -a "$RES" >> "$P"
  [ "$code" = 200 ]
}
while IFS="|" read -r tag src extra cenv; do
  [ -z "$tag" ] || [[ $tag == \#* ]] && continue
  d=$OUT/$tag; mkdir -p "$d"; : > "$d/server.log"
  log "== $tag start (src=$src extra=$extra) idle mem $(mem)"
  cmd="python -m vllm_omni.entrypoints.cli.main serve $MODEL --omni --host 0.0.0.0 --port $PORT --enable-diffusion-pipeline-profiler $PAR --num-gpus $NG $BASE_FLAGS $extra"
  echo "[server] PYTHONPATH=$src${PYEXTRA:+:$PYEXTRA} $SERVE_ENV ${cenv:-} $cmd" >> "$d/server.log"
  docker exec -d "$C" bash -lc "cd /tmp && export PYTHONPATH=$src${PYEXTRA:+:$PYEXTRA} $SERVE_ENV ${cenv:-} && exec $cmd >> $CW/out/$tag/server.log 2>&1"
  ok=0
  for i in $(seq 1 360); do
    sleep 10
    if curl -s -o /dev/null --noproxy '*' --max-time 5 "http://127.0.0.1:$PORT/health"; then ok=1; break; fi
    docker exec "$C" pgrep -f "cli.main serve" >/dev/null || { log "$tag server died at startup"; tail -20 "$d/server.log" >> "$P"; break; }
  done
  if [ $ok = 1 ]; then
    log "$tag up after $((i * 10)) s, mem $(mem)"
    request "$tag" warm "$WARM_STEPS" || log "$tag warm-up failed"
    for r in $(seq 1 "$NREQ"); do request "$tag" "timed$r" "$STEPS" || { log "$tag timed$r failed"; break; }; done
  fi
  docker restart -t 5 "$C" >/dev/null; sleep 15
  log "== $tag done, idle mem $(mem)"
done < "$CONFIGS"
log ALLDONE
