#!/usr/bin/env python3
"""Load each benchmark, print its size, answer balance and one sample, and open one image.

    python check_benchmarks.py                       # POPE, HallusionBench, MME, VQAv2
    python check_benchmarks.py --amber ~/data/AMBER  # also AMBER (repo clone + images)
    python check_benchmarks.py --coco ~/data/coco    # also COCO/CHAIR (annotations + val2014)

Run this once on your machine before Oct 19: it downloads the Hugging Face datasets into
the cache and fails loudly if any schema has changed.
"""
from __future__ import annotations

import lws  # noqa: F401

import argparse
import logging
import sys
from collections import Counter

from lws import benchmarks as B
from lws.data import POPE_SPLITS, load_pope

log = logging.getLogger("lws")


def show(name: str, items: list[B.Item]) -> None:
    answers = Counter(i.answer for i in items if isinstance(i.answer, str))
    first = next((i for i in items if i.image is not None), items[0])
    img = first.load_image()
    print(f"\n== {name}: {len(items)} items | answers {dict(answers.most_common(4))}")
    print(f"   sample {first.item_id}: {first.question!r} -> {first.answer!r}")
    print(f"   meta {first.meta}")
    print(f"   image {None if img is None else (img.size, img.mode)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--amber", default=None, help="AMBER repo clone with the images unzipped inside")
    p.add_argument("--coco", default=None, help="folder with annotations/instances_val2014.json and val2014/")
    p.add_argument("--skip", default="", help="comma list of pope,hallusionbench,mme,vqav2 to skip")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stdout)
    skip = set(args.skip.split(","))
    failures = []

    def run(name, fn):
        if name in skip:
            return
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - report every benchmark, then fail
            failures.append(name)
            print(f"\n!! {name} FAILED: {type(e).__name__}: {e}")

    def pope():
        pp = load_pope(list(POPE_SPLITS), 500, 0)
        r = pp.questions["adversarial"][0]
        print(f"\n== POPE: {sum(map(len, pp.questions.values()))} sampled questions; first adversarial "
              f"{r['key']}: {r['question']!r} -> {r['answer']}, image {pp.image(r['image_source']).size}")

    run("pope", pope)
    run("hallusionbench", lambda: show("HallusionBench", B.hallusionbench()))
    run("mme", lambda: show("MME perception", B.mme()))
    run("vqav2", lambda: show("VQAv2 (1,000 sampled)", B.vqav2(1000)))
    if args.amber:
        run("amber", lambda: (show("AMBER discriminative", B.amber(args.amber)),
                              show("AMBER generative", B.amber(args.amber, "generative"))))
    if args.coco:
        run("coco", lambda: show("COCO/CHAIR", B.coco_chair(args.coco)))
    print("\nall loaders OK" if not failures else f"\nFAILED: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
