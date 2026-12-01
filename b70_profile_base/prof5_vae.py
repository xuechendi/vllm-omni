import torch, collections
from torch.profiler import profile, ProfilerActivity
from vllm_omni.diffusion.models.qwen_image_21.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import install_wan_vae_fastpath
torch.manual_seed(0)
vae = AutoencoderKLQwenImage21().to("xpu", torch.bfloat16).eval()
install_wan_vae_fastpath(vae, level="lossless")
s = 2 ** (len(vae.config.dim_mult) - 1)
z = torch.randn(1, vae.config.z_dim, 1, 1024 // s, 1024 // s, device="xpu", dtype=torch.bfloat16)
with torch.inference_mode():
    for _ in range(3): vae.decode(z, return_dict=False)
    torch.xpu.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.XPU], record_shapes=True) as p:
        vae.decode(z, return_dict=False); torch.xpu.synchronize()
ka = p.key_averages(group_by_input_shape=True)
rows = [(e.self_device_time_total, e.key, e.count, str(e.input_shapes)[:110]) for e in ka if e.self_device_time_total > 0]
rows.sort(reverse=True)
tot = sum(r[0] for r in rows)
print(f"total self device {tot/1e3:.1f} ms")
for t, k, c, sh in rows[:40]: print(f"{t/1e3:7.2f} ms x{c:3d} {k[:40]:40s} {sh}")
