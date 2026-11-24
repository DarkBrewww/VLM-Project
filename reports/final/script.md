# Looking Without Seeing: speaker script for the recorded video

- **Video:** one recorded video of at most `10:00`, made from the final deck (reports/final/slides.pptx, built from reports/final/slides.md): `12` slides planned for `9:30`, which leaves `0:30` for hand-offs and pauses.
- **Speakers (proposed from the section owners; team decision pending):** Manush Patel (introduction, method, RQ1), Adwait Mali (RQ2, benchmarks, RQ3), Vignesh Mulbagal Venkataravanappa (RQ4, conclusion, takeaway). The slides of each speaker are listed in the recording plan.
- **Speaking rate:** `140` words per minute. Each slide's spoken words are within `±15%` of its time budget at this rate. The timing table is computed from this file by a script (checks/b8/sync_script.py, local scratch, not committed), not by hand.
- **Numbers** are written in digits exactly as on the slides; every one is registered in docs/pipeline/RESULTS.md (scripts/check_report_numbers.py, `0` unmatched). Read them as written: 0.948 is "point nine four eight", 9000 is "nine thousand".
- **Same text in the deck:** the Notes of every slide in slides.md (and slides.pptx) start with this slide's spoken text, after the Time and Speaker lines; the technical notes follow under "Details:". PowerPoint's teleprompter shows the spoken text first.
- **Model names** as on the slides: qwen (Qwen2.5-VL-3B), internvl (InternVL3-2B), llava (LLaVA-1.5-7B). FP is a false positive (a hallucinated "yes"); TP a correct "yes".

## Timing

Words are the spoken words of each slide, hand-off line included. Estimated time is words divided by `140` per minute. Numbers take longer to say than one word each, so the last column counts every number as read out ("0.948" as `4` words); use it as the realistic estimate and check it in the rehearsal.

<!-- timing:begin -->

| Slide | Speaker | Budget | Clock at end (budget) | Words | Estimated time | Clock at end (estimated) | Words vs budget | Estimated time, numbers read out |
|---|---|---|---|---|---|---|---|---|
| `1` | Manush (proposed) | `0:15` | `0:15` | `35` | `0:15` | `0:15` | `100%` | `0:15` |
| `2` | Manush (proposed) | `0:45` | `1:00` | `97` | `0:42` | `0:57` | `92%` | `0:42` |
| `3` | Manush (proposed) | `0:55` | `1:55` | `114` | `0:49` | `1:45` | `89%` | `0:57` |
| `4` | Manush (proposed) | `1:15` | `3:10` | `158` | `1:08` | `2:53` | `90%` | `1:14` |
| `5` | Adwait (proposed) | `0:55` | `4:05` | `119` | `0:51` | `3:44` | `93%` | `0:59` |
| `6` | Adwait (proposed) | `0:50` | `4:55` | `110` | `0:47` | `4:31` | `94%` | `0:51` |
| `7` | Adwait (proposed) | `0:35` | `5:30` | `72` | `0:31` | `5:02` | `88%` | `0:40` |
| `8` | Adwait (proposed) | `0:50` | `6:20` | `105` | `0:45` | `5:47` | `90%` | `0:51` |
| `9` | Vignesh (proposed) | `0:40` | `7:00` | `91` | `0:39` | `6:26` | `98%` | `0:40` |
| `10` | Vignesh (proposed) | `1:20` | `8:20` | `163` | `1:10` | `7:36` | `87%` | `1:19` |
| `11` | Vignesh (proposed) | `0:50` | `9:10` | `107` | `0:46` | `8:22` | `92%` | `0:46` |
| `12` | Vignesh (proposed) | `0:20` | `9:30` | `47` | `0:20` | `8:42` | `101%` | `0:20` |
| total | | `9:30` | | `1218` | `8:42` | | `92%` | `9:34` |

<!-- timing:end -->

## 1. Looking Without Seeing

Speaker: Manush (proposed) · Budget: `0:15` (clock `0:00` to `0:15`)

Hi, I am Manush Patel. With Adwait Mali and Vignesh Mulbagal Venkataravanappa, I will present Looking Without Seeing. We study small open vision-language models that say "yes" to objects that are not in the image.

## 2. Small VLMs say "yes" to objects that are not in the image

Speaker: Manush (proposed) · Budget: `0:45` (clock `0:15` to `1:00`)

Ask a small vision-language model whether there is a dog in the image. Even when there is no dog, it sometimes says yes. That is object hallucination. We measure it on POPE: yes-or-no questions about objects in COCO images. A hallucination is a "yes" to an absent object: a false positive, or FP. We test three models: qwen, internvl and llava.

RQ1: do false "yes" answers rely less on the image? RQ2: which layers pass the image to the answer? RQ3: can the answer pass flag hallucinations? RQ4: do two published fixes, VCD and PAI, reduce them?

## 3. We score yes/no from the logits, then change the image

Speaker: Manush (proposed) · Budget: `0:55` (clock `1:00` to `1:55`)

Our method has one core idea. We do not parse generated text. We run one forward pass and read the yes and no logits at the first answer position. That gives every answer a yes probability and a yes-no margin. Then we change the image and measure how far the answer moves: the flip rate, the KL divergence, and the shift in the yes-no gap.

There are six image conditions, from gray and blur to shuffled patches, a random other image, and no image at all. qwen runs on all 9000 POPE questions; internvl and llava on 1500. Our F1 matches published values: 85.99 versus 85.9 for qwen, and 85.98 versus 85.9 for llava.

## 4. Most of the hallucination reliance gap is a margin effect

Speaker: Manush (proposed) · Budget: `1:15` (clock `1:55` to `3:10`)

RQ1 asks whether hallucinated answers rely less on the image. Raw, they seem to. When we remove the image, qwen's false positives move much less than its correct "yes" answers: a KL of 0.077 versus 0.410.

But false positives start near the yes-no boundary; they are unsure. Removing the image pulls every answer toward the text-only prior, so confident correct answers have further to move. So we match on the starting margin: we compare each false positive only with correct answers that started at a similar gap.

After matching, the gap shrinks to 0.168 of its raw size for qwen, 0.203 for internvl and 0.156 for llava. It stays below zero for qwen and llava, so a small reliance deficit remains. For internvl, the interval includes zero. Weak visual evidence can itself make an answer unsure, so matching does not separate confidence from image neglect.

Hand-off (Manush to Adwait): Adwait will now show where in the model the image reaches the answer.

## 5. Blocking image access at one layer barely moves the average answer

Speaker: Adwait (proposed) · Budget: `0:55` (clock `3:10` to `4:05`)

Thanks, Manush. RQ2 asks which layers pass the image to the answer. Attention maps only show where the model looks, so we use a causal test. One layer at a time, we block the answer position from reading the image. Then we measure the drop in the log probability of the correct answer.

The drop is small. The largest mean drop is 0.0113 nats for qwen, 0.0040 for internvl and 0.0043 for llava. The bars below mark each model's image-access band, the layers with a clear effect. All three bands meet only at relative depth 0.406 to 0.417. That is a thin overlap, not evidence of a shared stage. Attention maps are descriptive; the knockout carries the causal claim.

## 6. For hallucinations, the knockout effect changes sign with depth

Speaker: Adwait (proposed) · Budget: `0:50` (clock `4:05` to `4:55`)

Hallucinations tell a different story. The figure shows false positives per layer; open markers are correct "yes" answers. At some layers, masking the image lowers the probability of the correct "no". At qwen layer 8 it drops by 0.088: there, the image helped the model say no.

At other layers, masking raises it: by 0.414 at internvl layer 16 and 0.209 at llava layer 14. Those are the dips below zero: there, the image pushed toward the hallucinated "yes". Correct answers move the same way, but far less. These contrasts are not margin-matched, and the size gap is partly built into the metric. The sign pattern is the robust part.

## 7. Beyond POPE, caption length decides which model looks worst

Speaker: Adwait (proposed) · Budget: `0:35` (clock `4:55` to `5:30`)

Before detection, a quick look beyond POPE. On AMBER yes-or-no questions, the models separate: qwen 88.4, internvl 85.9, llava 80.9. On captions, length decides the ranking. internvl writes 618.2 new tokens per AMBER caption on average; qwen writes 151.1. AMBER's Hal score counts captions with any hallucinated object, so it grows with length, and internvl looks worst. At equal length, on CHAIR-500, llava looks worst instead: CHAIR_s 25.2 versus 15.8 for internvl.

## 8. A one-pass detector flags hallucinations as unsure "yes" answers

Speaker: Adwait (proposed) · Budget: `0:50` (clock `5:30` to `6:20`)

RQ3 asks whether we can flag hallucinations cheaply. We train a logistic regression on seven features of the answer pass, such as the yes probability, the entropy and the yes-no gap. It needs no extra forward pass. On held-out POPE images, it beats plain confidence: AUROC 0.948 versus 0.849 for qwen.

But among "yes" answers alone, it only equals confidence. So it works by finding unsure "yes" answers. Reliance and attention features add nothing. It transfers to the AMBER benchmark for qwen, at 0.914, and for llava, at 0.901, but not for internvl, at 0.529.

Hand-off (Adwait to Vignesh): Vignesh will now test whether two published fixes reduce hallucination.

## 9. We test two published decoding fixes against a yes-rate control

Speaker: Vignesh (proposed) · Budget: `0:40` (clock `6:20` to `7:00`)

Thanks, Adwait. RQ4 tests two published decoding fixes. VCD contrasts the answer with one from a noised image. PAI boosts attention to the image, then guides the answer against a text-only pass. We add a control. It shifts greedy decoding to the method's yes rate, with no image information. So a method that only shifts the yes rate cannot beat it. We run qwen and llava against greedy decoding, on 8500 POPE questions and six more benchmarks. We use the published LLaVA-1.5 settings, tune nothing, and compare on the same items.

## 10. VCD lowers POPE accuracy and loses to a yes-rate shift

Speaker: Vignesh (proposed) · Budget: `1:20` (clock `7:00` to `8:20`)

The results are negative. VCD lowers POPE accuracy. Against greedy decoding, it loses 0.85 points for qwen and 1.42 for llava. Against the yes-rate control, it loses 1.14 and 1.81. So a constant shift that uses no image beats VCD's image contrast. The figure shows each method minus greedy, with paired confidence intervals.

PAI is almost identical to greedy. The reason is simple. Under the official code, its attention boost starts after the yes or no token, so the boost never reaches the answer.

On captions of equal length, both methods make qwen worse: CHAIR_s rises by 4.40 with VCD and 6.00 with PAI. VCD also fails our VQAv2 regression check in both models. The one gain is VCD on llava's HallusionBench pair accuracy: +3.96 points.

Why do we disagree with the VCD paper? Its main POPE gains are measured against sampled decoding. Under our protocol, llava's greedy accuracy is already above the published VCD accuracy, though with a different prompt and scoring.

## 11. Together: a hallucinated "yes" is mainly an unsure answer

Speaker: Vignesh (proposed) · Budget: `0:50` (clock `8:20` to `9:10`)

Putting it together. Across RQ1 and RQ3, a hallucinated "yes" looks mainly like an unsure answer. After margin matching, only a small reliance deficit remains. Detectors work by finding unsure "yes" answers. In RQ2, blocking image access at one layer moves the average answer little. In RQ4, VCD loses to a yes-rate shift that uses no image, and PAI does not reach the answer token.

This reading fits all four results, but none of them proves it. Weak visual evidence can itself make an answer unsure. Our limits: three small models, POPE existence questions on COCO, one prompt and one canvas, and few false positives per model.

## 12. Test mitigations against greedy decoding and a yes-rate control

Speaker: Vignesh (proposed) · Budget: `0:20` (clock `9:10` to `9:30`)

Our takeaway is for anyone who evaluates hallucination. Compare hallucinated and correct answers at equal confidence. Test mitigations against greedy decoding and a yes-rate control. Report caption length next to caption hallucination. The paper, the full report and the code are listed here. Thank you for watching.

## Recording plan

Each speaker records only their own slides, in this order:

<!-- speakers:begin -->

| Speaker | Slides (sections) | Budget | Words | Estimated time |
|---|---|---|---|---|
| Manush (proposed) | `1` to `4`: Title, Introduction, Method, RQ1 · Visual reliance | `3:10` | `404` | `2:53` |
| Adwait (proposed) | `5` to `8`: RQ2 · Layers, Benchmarks beyond POPE, RQ3 · Detection | `3:10` | `406` | `2:54` |
| Vignesh (proposed) | `9` to `12`: RQ4 · Mitigation, Conclusion, Takeaway | `3:10` | `408` | `2:55` |

<!-- speakers:end -->

The outgoing speaker says the hand-off line; the next speaker opens with "Thanks". Pick one of the two ways below.

### Option A: one recorded video call with the deck shared

1. One person (proposed: Manush) hosts the call (Zoom, Teams or Meet), opens reports/final/slides.pptx as a slide show and shares that window. Cameras off unless the team decides otherwise; everyone is muted except the current speaker.
2. Start the recording, set to 1080p where the tool allows it, and wait a moment before the first word.
3. Each speaker reads their slides from this script (printed, or script.pdf on a second screen). The host advances the slides on the speaker's cue; the hand-off line tells the next speaker to unmute.
4. Stop after the last slide, trim the silence at the start and end, and export one MP4.
Natural hand-offs in one take; a bad slide means repeating the take or cutting in a video editor.

### Option B: PowerPoint Record per speaker, then one export

1. Use one copy of reports/final/slides.pptx and pass it from speaker to speaker in slide order (Manush, Adwait, Vignesh). Use desktop PowerPoint (`Microsoft 365`) with the Record tab.
2. Each speaker selects their first slide and chooses Record, From Current Slide. Pick the Teleprompter view: it shows the slide's Notes, which start with this script's spoken text. Use the headset microphone; camera off unless the team decides otherwise.
3. Record your slides only and stop after your last one. PowerPoint keeps the narration and the timing per slide. To redo one slide, clear the recording on the current slide and record it again. Narration is not recorded during slide transitions, so pause briefly after each slide change before you speak.
4. Pass the file on. When all three have recorded, check in Slide Sorter that every slide shows a timing and has its audio.
5. File, Export, Create a Video: Full HD (1080p), "Use Recorded Timings and Narrations", Create Video. This writes one MP4 with the recorded timings and narrations.

Each slide can be re-recorded without repeating the others; the hand-offs are between separate recordings, so keep the pause after each hand-off line short.

### Checklist

- Quiet room and a headset microphone (not the laptop microphone); notifications off.
- A short audio test before recording: listen back for level and background noise.
- One rehearsal run of the whole script with a timer, in slide order and with the hand-offs; each speaker stays within their budget in the table above. If a slide runs long, cut words, not numbers.
- Recording and export at 1080p.
- Final MP4 at most `10:00`; watch it once from start to end before submitting.
- When the team confirms the speakers, change the Speaker lines in slides.md and in this script together, then rerun the timing script, which checks that they match.
