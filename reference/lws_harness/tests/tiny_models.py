"""Build tiny, randomly initialised stand-ins for the three model families, saved to disk.

They have the real architectures, processors and chat-template structure, but a few
thousand parameters and a toy word-level tokenizer, so the full pipeline (loading
through from_pretrained, image-token expansion, forward pass, yes/no scoring, greedy
check) can be tested on a CPU without downloading anything. Their answers are noise.

    python tests/tiny_models.py OUT_DIR    # writes OUT_DIR/{qwen2_5_vl,internvl,llava}
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    CLIPImageProcessor, GotOcr2ImageProcessor, InternVLConfig, InternVLForConditionalGeneration,
    InternVLProcessor, LlavaConfig, LlavaForConditionalGeneration, LlavaProcessor, PreTrainedTokenizerFast,
    InternVLVideoProcessor, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor,
    Qwen2VLImageProcessor, Qwen2VLVideoProcessor,
)

WORDS = ("Is there a an in the image ? Answer question using single word . Yes yes No no "
         "person car dog cat chair table cup bottle bird book snowboard bench truck bus horse "
         "You are helpful assistant system user USER ASSISTANT : \n").split(" ")
OPENAI_MEAN, OPENAI_STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

QWEN_TEMPLATE = (
    "{% for message in messages %}{% if loop.first and message['role'] != 'system' %}"
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n{% endif %}"
    "<|im_start|>{{ message['role'] }}\n{% for c in message['content'] %}"
    "{% if c['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
    "{% elif c['type'] == 'text' %}{{ c['text'] }}{% endif %}{% endfor %}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
INTERNVL_TEMPLATE = QWEN_TEMPLATE.replace("<|vision_start|><|image_pad|><|vision_end|>", "<IMG_CONTEXT>\n")
LLAVA_TEMPLATE = (
    "{% for message in messages %}{{ message['role'].upper() + ': ' }}"
    "{% for c in message['content'] | selectattr('type', 'equalto', 'image') %}{{ '<image>\n' }}{% endfor %}"
    "{% for c in message['content'] | selectattr('type', 'equalto', 'text') %}{{ c['text'] + ' ' }}{% endfor %}"
    "{% endfor %}{% if add_generation_prompt %}{{ 'ASSISTANT:' }}{% endif %}")


def make_tokenizer(specials: list[str], named: dict[str, str], **kw) -> PreTrainedTokenizerFast:
    vocab = {}
    for w in ["[UNK]", "[PAD]", *specials, *WORDS]:
        vocab.setdefault(w, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation()])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]",
                                   extra_special_tokens=named or None, **kw)
    fast.add_tokens(specials, special_tokens=True)  # never split by the pre-tokenizer
    return fast


def build_qwen(out: Path) -> None:
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>",
                "<|image_pad|>", "<|video_pad|>"]
    tok = make_tokenizer(specials, {}, eos_token="<|im_end|>")
    ids = {s: tok.convert_tokens_to_ids(s) for s in specials}
    ip = Qwen2VLImageProcessor(patch_size=14, merge_size=2, temporal_patch_size=2, image_mean=OPENAI_MEAN,
                               image_std=OPENAI_STD, min_pixels=56 * 56, max_pixels=28 * 28 * 1280)
    proc = Qwen2_5_VLProcessor(image_processor=ip, tokenizer=tok, video_processor=Qwen2VLVideoProcessor(),
                               chat_template=QWEN_TEMPLATE)
    cfg = Qwen2_5_VLConfig(
        text_config=dict(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                         rope_parameters={"rope_type": "default", "rope_theta": 1e6, "mrope_section": [2, 3, 3]},
                         bos_token_id=ids["<|endoftext|>"], eos_token_id=ids["<|im_end|>"]),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           patch_size=14, spatial_merge_size=2, temporal_patch_size=2, window_size=112,
                           fullatt_block_indexes=[1]),
        image_token_id=ids["<|image_pad|>"], video_token_id=ids["<|video_pad|>"],
        vision_start_token_id=ids["<|vision_start|>"], vision_end_token_id=ids["<|vision_end|>"])
    torch.manual_seed(0)
    model = Qwen2_5_VLForConditionalGeneration(cfg)
    model.generation_config.do_sample = False
    model.save_pretrained(out)
    proc.save_pretrained(out)


def build_internvl(out: Path) -> None:
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<img>", "</img>", "<IMG_CONTEXT>", "<video>"]
    named = {"start_image_token": "<img>", "end_image_token": "</img>", "context_image_token": "<IMG_CONTEXT>",
             "video_token": "<video>"}
    tok = make_tokenizer(specials, named, eos_token="<|im_end|>")
    ip = GotOcr2ImageProcessor(size={"height": 448, "width": 448}, crop_to_patches=False, image_mean=IMAGENET_MEAN,
                               image_std=IMAGENET_STD, max_patches=12)
    proc = InternVLProcessor(image_processor=ip, tokenizer=tok, video_processor=InternVLVideoProcessor(),
                             image_seq_length=256, chat_template=INTERNVL_TEMPLATE)
    cfg = InternVLConfig(
        vision_config=dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                           image_size=[448, 448], patch_size=[14, 14]),
        text_config=dict(model_type="qwen2", vocab_size=len(tok), hidden_size=64, intermediate_size=128,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=4096),
        image_token_id=tok.convert_tokens_to_ids("<IMG_CONTEXT>"), image_seq_length=256, downsample_ratio=0.5)
    torch.manual_seed(0)
    model = InternVLForConditionalGeneration(cfg)
    model.save_pretrained(out)
    proc.save_pretrained(out)


def build_llava(out: Path) -> None:
    specials = ["<s>", "</s>", "<image>"]
    tok = make_tokenizer(specials, {"image_token": "<image>"}, bos_token="<s>", eos_token="</s>")
    ip = CLIPImageProcessor(size={"shortest_edge": 336}, crop_size={"height": 336, "width": 336},
                            image_mean=OPENAI_MEAN, image_std=OPENAI_STD)
    proc = LlavaProcessor(image_processor=ip, tokenizer=tok, patch_size=14, vision_feature_select_strategy="default",
                          num_additional_image_tokens=1, chat_template=LLAVA_TEMPLATE)
    cfg = LlavaConfig(
        vision_config=dict(model_type="clip_vision_model", hidden_size=32, intermediate_size=64, projection_dim=32,
                           num_hidden_layers=2, num_attention_heads=2, image_size=336, patch_size=14),
        text_config=dict(model_type="llama", vocab_size=len(tok), hidden_size=64, intermediate_size=128,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, head_dim=16,
                         max_position_embeddings=4096),
        image_token_index=tok.convert_tokens_to_ids("<image>"), image_seq_length=576, vision_feature_layer=-2)
    torch.manual_seed(0)
    model = LlavaForConditionalGeneration(cfg)
    model.save_pretrained(out)
    proc.save_pretrained(out)


def main(root: str) -> None:
    root_p = Path(root)
    for name, fn in (("qwen2_5_vl", build_qwen), ("internvl", build_internvl), ("llava", build_llava)):
        fn(root_p / name)
        print("wrote", root_p / name)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/_tiny")
