# SPDX-License-Identifier: Apache-2.0
"""Qwen-Image-2.1 VAE decode: latency, peak memory and decoded images at the lossless and channels_last levels.

usage: bench_artifacts.py <device> <vae dir> <image dir> <out dir> <revision label>

For every input image and size, the image is resized to the square size, encoded once with the reference encoder
(fast path off), and decoded at each level: 3 warm-up decodes, then 10 timed decodes (synchronized wall clock).
Writes <out>/records.json (environment, every timing sample, peak memory, PSNR/SSIM) and the decoded PNGs.
ABLATE=tail_off,fusion_off (either or both) disables XPU channels_last changes on the candidate, to attribute time
and memory. "median_ms" is the upper median (6th of 10 sorted samples). "sha256" hashes the raw decoded bf16 tensor,
for bitwise comparison of revisions.
"""

import glob
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import (
    install_wan_vae_fastpath,
    uninstall_wan_vae_fastpath,
)
from vllm_omni.diffusion.models.qwen_image_21.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21

device, vae_dir, image_dir, out_dir, revision = sys.argv[1:6]
ABLATE = os.environ.get("ABLATE", "")
for part in filter(None, ABLATE.split(",")):
    if part == "tail_off":
        from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import install as _install

        _install._channels_first_tail = lambda component, family: frozenset()
    elif part == "fusion_off":
        from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import forwards as _forwards

        _forwards._conv_add_residual = lambda *args: None
    else:
        raise SystemExit(f"unknown ABLATE part {part!r}")
dev = getattr(torch, device)
os.makedirs(out_dir, exist_ok=True)
SIZES = (512, 1024, 1536)
LEVELS = ("lossless", "channels_last")


def psnr(a, b):
    return 10 * torch.log10(4.0 / ((a - b) ** 2).mean()).item()


def ssim(a, b):
    g = torch.exp(-((torch.arange(11, device=a.device) - 5.0) ** 2) / (2 * 1.5**2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(a.shape[1], 1, 11, 11)

    def mu(t):
        return F.conv2d(t, w, groups=t.shape[1])

    ma, mb = mu(a), mu(b)
    va, vb, cab = mu(a * a) - ma**2, mu(b * b) - mb**2, mu(a * b) - ma * mb
    c1, c2 = 0.01**2, 0.03**2
    return (((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))).mean().item()


def to_png(t, path):
    rgb = ((t[0, :3].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(rgb).save(path)


vae = AutoencoderKLQwenImage21.from_pretrained(vae_dir, torch_dtype=torch.bfloat16).to(device).eval()
import vllm_omni  # noqa: E402

env = {
    "revision": revision,
    "ablate": ABLATE or None,
    "vllm_omni_path": vllm_omni.__file__,
    "torch": torch.__version__,
    "device": dev.get_device_name(0),
    "python": platform.python_version(),
    "dtype": "bfloat16",
    "vae": vae_dir,
}
records = []
images = sorted(glob.glob(os.path.join(image_dir, "*.png")))
for size in SIZES:
    for index, path in enumerate(images if size == 1024 else images[:1]):
        im = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
        im.save(os.path.join(out_dir, f"input_{index}_{size}.png"))
        x = torch.from_numpy(np.asarray(im)).permute(2, 0, 1)[None, :, None].float().div(127.5).sub(1)
        x = torch.cat([x, torch.ones_like(x[:, :1])], dim=1).to(device, torch.bfloat16)
        with torch.inference_mode():
            install_wan_vae_fastpath(vae, level="off")
            z = vae.encode(x).latent_dist.mode()
            uninstall_wan_vae_fastpath(vae)
            outs = {}
            for level in LEVELS:
                install_wan_vae_fastpath(vae, level=level)
                for _ in range(3):
                    vae.decode(z, return_dict=False)
                dev.synchronize()
                dev.reset_peak_memory_stats()
                samples = []
                for _ in range(10):
                    dev.synchronize()
                    t = time.perf_counter()
                    out = vae.decode(z, return_dict=False)[0]
                    dev.synchronize()
                    samples.append((time.perf_counter() - t) * 1e3)
                peak = dev.max_memory_allocated() / 2**20
                digest = hashlib.sha256(out.contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()
                outs[level] = out.float().clamp(-1, 1)[:, :, 0]
                to_png(outs[level], os.path.join(out_dir, f"decoded_{index}_{size}_{level}.png"))
                uninstall_wan_vae_fastpath(vae)
                records.append(
                    {
                        "image": os.path.basename(path),
                        "size": size,
                        "level": level,
                        "samples_ms": [round(s, 3) for s in samples],
                        "median_ms": round(sorted(samples)[5], 2),
                        "peak_mib": round(peak, 1),
                        "sha256": digest,
                    }
                )
        ref, orig = outs["lossless"], x.float()[:, :, 0]
        for record in records[-len(LEVELS) :]:
            o = outs[record["level"]]
            record["psnr_vs_lossless_db"] = None if record["level"] == "lossless" else round(psnr(o, ref), 2)
            record["ssim_vs_lossless"] = None if record["level"] == "lossless" else round(ssim((o + 1) / 2, (ref + 1) / 2), 6)
            record["psnr_vs_input_db"] = round(psnr(o, orig), 2)
        for record in records[-len(LEVELS) :]:
            print(json.dumps(record | {"samples_ms": None}), flush=True)
json.dump({"env": env, "records": records}, open(os.path.join(out_dir, "records.json"), "w"), indent=1)
