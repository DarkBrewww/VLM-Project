# Looking Without Seeing: speaker script for the recorded video

- **Video:** one recorded video of `5:00` to `7:00` (course format), made from the final deck (reports/final/slides.pptx, built from reports/final/slides.md): `6` slides planned for `6:00`, which leaves room for hand-offs and pauses inside `7:00`.
- **Speakers (agreed):** Manush Patel (slides `1` and `2`: title and motivation, method), Adwait Mali (slides `3` and `4`: midterm roadblocks, final results I), Vignesh Mulbagal Venkataravanappa (slides `5` and `6`: final results II, conclusion and future scope). The slides of each speaker are listed in the recording plan.
- **Speaking rate:** `140` words per minute. Each slide's spoken words are within `±15%` of its time budget at this rate. The timing table is computed from this file by a script (checks/b13/sync_script.py, local scratch, not committed), not by hand.
- **Numbers** are written in digits exactly as on the slides; every one is registered in docs/pipeline/RESULTS.md (scripts/check_report_numbers.py, `0` unmatched). Read them as written: 0.948 is "point nine four eight", 9000 is "nine thousand".
- **Same text in the deck:** the Notes of every slide in slides.md (and slides.pptx) start with this slide's spoken text, after the Time and Speaker lines; the technical notes follow under "Details:". PowerPoint's teleprompter shows the spoken text first.
- **Model names** as on the slides: qwen (Qwen2.5-VL-3B), internvl (InternVL3-2B), llava (LLaVA-1.5-7B). FP is a false positive (a hallucinated "yes"); TP a correct "yes".

## Timing

Words are the spoken words of each slide, hand-off line included. Estimated time is words divided by `140` per minute. Numbers take longer to say than one word each, so the last column counts every number as read out ("0.948" as `4` words); use it as the realistic estimate and check it in the rehearsal.

<!-- timing:begin -->

| Slide | Speaker | Budget | Clock at end (budget) | Words | Estimated time | Clock at end (estimated) | Words vs budget | Estimated time, numbers read out |
|---|---|---|---|---|---|---|---|---|
| `1` | Manush | `1:00` | `1:00` | `139` | `1:00` | `1:00` | `99%` | `1:00` |
| `2` | Manush | `0:45` | `1:45` | `101` | `0:43` | `1:43` | `96%` | `0:43` |
| `3` | Adwait | `1:00` | `2:45` | `132` | `0:57` | `2:39` | `94%` | `1:00` |
| `4` | Adwait | `1:10` | `3:55` | `166` | `1:11` | `3:51` | `102%` | `1:19` |
| `5` | Vignesh | `1:10` | `5:05` | `146` | `1:03` | `4:53` | `89%` | `1:13` |
| `6` | Vignesh | `0:55` | `6:00` | `126` | `0:54` | `5:47` | `98%` | `0:54` |
| total | | `6:00` | | `810` | `5:47` | | `96%` | `6:09` |

<!-- timing:end -->

## 1. Looking Without Seeing

Speaker: Manush · Budget: `1:00` (clock `0:00` to `1:00`)

Hi, I am Manush Patel. With Adwait Mali and Vignesh Mulbagal Venkataravanappa, I will present Looking Without Seeing.

Here is a real example from POPE. Asked whether there is a backpack in this photo, qwen says yes, but there is no backpack. That is object hallucination. And when we remove the image, its yes probability for the backpack barely moves, while for the person, who is really there, it falls to the yes-no boundary. A fixed rule picked this typical case, not the most striking one.

So does the model ignore the image when it hallucinates? We test that in three small open models, qwen, internvl and llava, with four questions. RQ1: do hallucinated answers rely less on the image? RQ2: which layers pass the image to the answer? RQ3: can we detect hallucinations? RQ4: do published fixes help?

## 2. We score yes/no from logits, then change one step per question

Speaker: Manush · Budget: `0:45` (clock `1:00` to `1:45`)

Our method in one diagram. We do not parse generated text. One forward pass gives the yes and no logits at the first answer position, so every answer has a yes probability and a yes-no margin. Each research question changes one step. RQ1 changes the image: gray, blur, shuffled patches, a random image, or none. RQ2 blocks the answer from reading the image at one layer. RQ3 trains a detector on features of this pass. RQ4 changes decoding with VCD and PAI, against a control that only shifts the yes rate.

Hand-off (Manush to Adwait): Adwait will now show how we solved our midterm roadblocks.

## 3. Every roadblock from our midterm now has a fix and a result

Speaker: Adwait · Budget: `1:00` (clock `1:45` to `2:45`)

Thanks, Manush. Our midterm report named four roadblocks. First, a margin confound. Hallucinated answers start closer to the yes-no boundary, so they could move less just because they are unsure. We now compare each false positive only with correct answers that started at a similar margin, in RQ1 and now also in RQ2.

Second, too few false positives per split: qwen had only 23 on 1500 questions. We ran qwen on all 9000 POPE questions, which gives 190, and pooled the splits with a bootstrap that resamples whole items.

Third, POPE was our only benchmark. We added AMBER, CHAIR-500, HallusionBench, MME and VQAv2, and found that caption length decides which model looks worst. Fourth, RQ3 and RQ4 were only plans. Both are done: the detector works, and neither fix beats greedy decoding consistently.

## 4. Most of the hallucination reliance gap is a margin effect

Speaker: Adwait · Budget: `1:10` (clock `2:45` to `3:55`)

Raw, hallucinations seem to ignore the image. Without it, qwen's false positives move much less than its correct "yes" answers: a KL of 0.077 versus 0.410. But false positives start near the boundary; confident answers have further to move. After matching on the starting margin, only 0.168 of the gap remains for qwen, 0.203 for internvl and 0.156 for llava. A small deficit stays for qwen and llava; for internvl, the interval includes zero. Matching cannot tell whether weak evidence made the answer unsure.

In RQ2, attention maps only show where the model looks; our causal test, a knockout, blocks the answer from the image at one layer. Matched on margin, the shift of the yes-no gap differs between false and correct answers at only 3 of 36, 4 of 28 and 2 of 32 layers, close to chance. Caveat: the least confident false positives have no match, so qwen keeps 14 of its 24.

Hand-off (Adwait to Vignesh): Vignesh will now show the benchmarks, the detector and the fixes.

## 5. Neither fix beats greedy; a cheap detector finds unsure answers

Speaker: Vignesh · Budget: `1:10` (clock `3:55` to `5:05`)

Thanks, Adwait. First, the benchmarks beyond POPE. On AMBER captions, internvl looks worst, but it writes 618.2 new tokens per caption on average, against 151.1 for qwen, and AMBER's Hal score grows with length. At equal length, on CHAIR-500, llava looks worst instead.

RQ3: a logistic regression on seven features of the answer pass flags hallucinations with an AUROC of 0.948 for qwen, against 0.849 for confidence alone. But among "yes" answers it only equals confidence: it works by finding unsure "yes" answers.

RQ4, in the figure, is negative. VCD lowers POPE accuracy, by 0.85 points for qwen and 1.42 for llava, and it loses to a yes-rate shift that uses no image. PAI changes almost nothing, because its attention boost starts after the answer token. Both raise qwen's caption hallucination at equal length. The only gains are two llava cells: VCD on HallusionBench pairs, by 3.96 points, and PAI on AMBER captions, where it lowers CHAIR by 1.19.

## 6. A hallucinated "yes" is mainly an unsure answer

Speaker: Vignesh · Budget: `0:55` (clock `5:05` to `6:00`)

Putting it together: a hallucinated "yes" is mainly an unsure answer. After margin matching, little of the reliance gap remains, the detector finds unsure "yes" answers, and VCD loses to a shift that uses no image. This fits all four results, but none of them proves it, since weak visual evidence can itself make an answer unsure.

Our takeaway for evaluation: compare hallucinated and correct answers at equal confidence, and test every fix against greedy decoding and a yes-rate control. For future work, we would knock out windows of layers, test larger models and other prompts beyond POPE, and design fixes that act at the answer token. The report and the code, with every number traced to its command, are listed here. Thank you for watching.

## Recording plan

Each speaker records only their own slides, in this order:

<!-- speakers:begin -->

| Speaker | Slides (sections) | Budget | Words | Estimated time |
|---|---|---|---|---|
| Manush | `1` to `2`: Title and motivation, Method | `1:45` | `240` | `1:43` |
| Adwait | `3` to `4`: Midterm roadblocks, Final results I · RQ1 and RQ2 | `2:10` | `298` | `2:08` |
| Vignesh | `5` to `6`: Final results II · Benchmarks, RQ3, RQ4, Conclusion and future scope | `2:05` | `272` | `1:57` |

<!-- speakers:end -->

The outgoing speaker says the hand-off line; the next speaker opens with "Thanks". Pick one of the two ways below.

### Option A: one recorded video call with the deck shared

1. Manush hosts the call (Zoom, Teams or Meet), opens reports/final/slides.pptx as a slide show and shares that window. Cameras off unless the team decides otherwise; everyone is muted except the current speaker.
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
- Slide `2` (method) stays within its `0:45` (the course asks for `30` to `45` seconds).
- Recording and export at 1080p.
- Final MP4 between `5:00` and `7:00`; watch it once from start to end before submitting.
- If the speakers change, change the Speaker lines in slides.md and in this script together, then rerun the timing script, which checks that they match.
