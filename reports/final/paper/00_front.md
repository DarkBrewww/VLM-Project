# Looking Without Seeing: Visual Reliance and Object Hallucination in Small Open Vision-Language Models

**Adwait Mali, Manush Patel, Vignesh Mulbagal Venkataravanappa**

## Abstract

Small open vision-language models (VLMs) still say "yes" when asked about objects that are not in the image. We study Qwen2.5-VL-3B (qwen), InternVL3-2B (internvl) and LLaVA-1.5-7B (llava) with one harness that scores yes/no answers from the answer logits. **RQ1:** removing the image moves hallucinated "yes" answers (FP) far less than correct ones (TP), but FP answers start nearer p(yes) = `0.5`. Against TP answers of a similar starting margin, only 0.168, 0.203 and 0.156 of the no-image KL difference remain: a small reliance deficit in qwen and llava. **RQ2:** blocking the answer's access to the image at one layer barely changes it (largest mean drop 0.0113 nats). **RQ3:** a detector on the answer pass flags FP better than confidence (test AUROC 0.948 vs 0.849 for qwen) only because it knows the answer direction. **RQ4:** VCD lowers POPE accuracy and loses to a control that only shifts the yes rate; PAI leaves it unchanged; on captions of equal length, both raise qwen's hallucination. Hallucinated answers are mainly low-confidence answers.
