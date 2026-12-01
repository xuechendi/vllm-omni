import torch, torch.nn.functional as F
torch.manual_seed(0)
shapes = [(144,144,1024,3,5),(288,288,512,3,5),(576,576,256,3,5),(1152,1152,128,3,7),(1152,1152,64,3,10),
          (288,288,1024,3,1),(576,576,512,3,1),(1152,1152,256,3,1),(288,144,1024,3,1),(576,288,512,3,1),(1152,576,256,3,1),
          (288,144,1024,1,1),(576,288,512,1,1),(1152,576,256,1,1),(144,3,1024,3,1)]
def t(fn, n=10):
    for _ in range(3): fn()
    torch.xpu.synchronize(); s=torch.xpu.Event(enable_timing=True); e=torch.xpu.Event(enable_timing=True)
    s.record(); [fn() for _ in range(n)]; e.record(); torch.xpu.synchronize(); return s.elapsed_time(e)/n
tot = {}
print(f"{'cin->cout@HxW k':22s} {'x':>3s} | {'nchw+b':>7s} {'nchw':>7s} {'cl+b':>7s} {'cl':>7s} {'cl io':>7s} {'5d+b':>7s}  ms per call")
with torch.inference_mode():
  for ci, co, hw, k, cnt in shapes:
    x = torch.randn(1, ci, hw, hw, device="xpu", dtype=torch.bfloat16)
    w = torch.randn(co, ci, k, k, device="xpu", dtype=torch.bfloat16) * 0.02; b = torch.randn(co, device="xpu", dtype=torch.bfloat16)
    p = k // 2
    xc = x.contiguous(memory_format=torch.channels_last); wc = w.contiguous(memory_format=torch.channels_last)
    x5 = x.unsqueeze(2); w5 = w.unsqueeze(2)
    r = {
      "nchw+b": t(lambda: F.conv2d(x, w, b, padding=p)),
      "nchw": t(lambda: F.conv2d(x, w, None, padding=p)),
      "cl+b": t(lambda: F.conv2d(xc, wc, b, padding=p)),
      "cl": t(lambda: F.conv2d(xc, wc, None, padding=p)),
      "cl io": t(lambda: F.conv2d(xc, w, b, padding=p)),
      "5d+b": t(lambda: F.conv3d(x5, w5, b, padding=(0, p, p))),
    }
    for kk, v in r.items(): tot[kk] = tot.get(kk, 0) + v * cnt
    print(f"{ci:4d}->{co:4d}@{hw:4d} k{k}      {cnt:3d} | " + " ".join(f"{v:7.3f}" for v in r.values()))
    del x, xc, x5
  print("weighted total ms (decoder mix): " + "  ".join(f"{k} {v:.1f}" for k, v in tot.items()))
  best = 0
