"""Step-by-step load test for the segfault in the check run. Usage: python diagnose.py STEP"""
import faulthandler, os, sys, time
faulthandler.enable()
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
step = sys.argv[1]
MID = "Qwen/Qwen2.5-VL-3B-Instruct"
t = time.time()
import torch
print("torch", torch.__version__, "mps available:", torch.backends.mps.is_available(), flush=True)
if step == "mps":
    x = torch.randn(256, 256, device="mps", dtype=torch.float16); print("mps matmul ok", float((x @ x).sum()), flush=True)
elif step == "processor":
    from transformers import AutoConfig, AutoProcessor
    AutoConfig.from_pretrained(MID); AutoProcessor.from_pretrained(MID); print("config + processor ok", flush=True)
elif step in ("cpu", "cpu_then_mps", "direct_mps", "datasets_then_mps"):
    if step == "datasets_then_mps":
        import datasets  # same import order as run_pope.py
    from transformers import AutoModelForImageTextToText
    target = "cpu" if step in ("cpu", "cpu_then_mps") else "mps"
    m = AutoModelForImageTextToText.from_pretrained(MID, dtype=torch.float16, attn_implementation="sdpa", device_map=target).eval()
    print("loaded on", target, flush=True)
    if step == "cpu_then_mps":
        m = m.to("mps"); print("moved to mps", flush=True)
    dev = next(m.parameters()).device
    with torch.no_grad():
        out = m(input_ids=torch.tensor([[9707, 11, 1879]], device=dev), logits_to_keep=1)
    print("text forward ok on", dev, "nan:", bool(torch.isnan(out.logits).any()), flush=True)
print(f"STEP {step} OK in {time.time()-t:.0f}s", flush=True)
