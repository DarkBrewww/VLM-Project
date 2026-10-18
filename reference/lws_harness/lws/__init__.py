"""Looking Without Seeing: evaluation harness for object hallucination in small open VLMs.

Built from the POPE smoke test (smoke_test.py). Modules:
    models      shared loader and yes/no scoring for Qwen2.5-VL, InternVL3 and LLaVA-1.5
    conditions  the seven RQ1 image conditions
    data        POPE loader (same sampling as the smoke test)
    benchmarks  loaders for HallusionBench, AMBER, MME, VQAv2 and COCO (CHAIR)
    results     resumable CSV output
    stats       POPE metrics, paired comparisons and RQ1 reliance scores
"""
import os

# PyTorch reads this when it initializes, so it has to be set before anything imports torch.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
