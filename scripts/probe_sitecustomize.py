# Test-only probe for PR #11639: per DistributedVaeExecutor.gather_tensors call, log rank, bytes,
# device-synchronized ms, receive-buffer address and device memory in use (driver view,
# mem_get_info) to $PR11639_PROBE_OUT. No effect when the env var is unset.
import os

_out = os.environ.get("PR11639_PROBE_OUT")
if _out:
    import builtins
    import sys

    _KEY = "vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor"
    _orig_import = builtins.__import__
    _done = False

    def _patch():
        import time

        import torch
        import torch.distributed as dist

        m = sys.modules[_KEY]
        orig = m.DistributedVaeExecutor.gather_tensors

        def timed(self, tensor, *args, **kwargs):
            torch.xpu.synchronize()
            t = time.perf_counter()
            r = orig(self, tensor, *args, **kwargs)
            torch.xpu.synchronize()
            dt = (time.perf_counter() - t) * 1e3
            free, total = torch.xpu.mem_get_info()
            ptr = r[0].data_ptr() if r else 0
            with open(_out, "a") as f:
                f.write(
                    f"rank={dist.get_rank()} bytes={tensor.numel() * tensor.element_size()} ms={dt:.1f} "
                    f"recv_ptr=0x{ptr:x} used_mib={(total - free) / 2**20:.0f} "
                    f"alloc_mib={torch.xpu.memory_allocated() / 2**20:.0f} reserved_mib={torch.xpu.memory_reserved() / 2**20:.0f}\n"
                )
            return r

        m.DistributedVaeExecutor.gather_tensors = timed

        orig_sync = m.DistributedVaeExecutor._sync_final_result

        def timed_sync(self, *args, **kwargs):
            free0, total = torch.xpu.mem_get_info()
            r = orig_sync(self, *args, **kwargs)
            torch.xpu.synchronize()
            free1, _ = torch.xpu.mem_get_info()
            with open(_out, "a") as f:
                f.write(
                    f"rank={dist.get_rank()} final_broadcast bytes={r.numel() * r.element_size()} "
                    f"ptr=0x{r.data_ptr():x} used_before={(total - free0) / 2**20:.0f} used_after={(total - free1) / 2**20:.0f}\n"
                )
            return r

        m.DistributedVaeExecutor._sync_final_result = timed_sync

    def _hook(name, *a, **k):
        global _done
        mod = _orig_import(name, *a, **k)
        if not _done and _KEY in sys.modules and hasattr(sys.modules[_KEY], "DistributedVaeExecutor"):
            _done = True
            builtins.__import__ = _orig_import
            _patch()
        return mod

    builtins.__import__ = _hook
