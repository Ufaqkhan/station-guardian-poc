"""Queue VACE requests for a grid of settings (every combination of the values given).

  python scripts/vace_submit.py --inputs A15_w16_sil21 --tag p1 --seeds 1 2 --guidance 3 5 --cond 1.0 1.25
Each request is named <inputs>_<tag>_g<guidance>_c<cond>_k<steps>_f<shift>_s<seed>; outputs go to
work/vace/runs/<tag>/. The prompt = fixed camera/scene text + the two characters (cast.py) + the beat's script line.
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import cast  # noqa: E402
import story  # noqa: E402
from sg_paths import ROOT  # noqa: E402

SAFE = ("Both are adults. Nothing sexual: their faces never touch, no kissing, no groping. No weapons, no injuries, no "
        "other people. Natural, realistic human motion and anatomy; both people stay fully visible and keep the same "
        "clothes, hair and faces throughout.")


def prompt_for(beat_ids):
    """Camera + characters + the script line of every beat the window covers (in order) + the safety line."""
    if isinstance(beat_ids, str):
        beat_ids = [beat_ids]
    allb = {x["id"]: x for x in story.BEATS + story.TWIN}
    see = " Then: ".join(allb[b]["see"] for b in beat_ids)
    return (story.CAMERA + "On the near bench are two people: a woman, " + cast.LOOK["woman"] + "; and a man, "
            + cast.LOOK["man"] + ". " + see + " " + SAFE)


def fmt(v):
    return ("%g" % v).replace(".", "p")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True, help="name in work/vace/inputs/ (without .npz)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--guidance", type=float, nargs="+", default=[5.0])
    ap.add_argument("--cond", type=float, nargs="+", default=[1.0], help="VACE conditioning_scale")
    ap.add_argument("--steps", type=int, nargs="+", default=[30])
    ap.add_argument("--shift", type=float, nargs="+", default=[5.0])
    ap.add_argument("--refs", nargs="*", default=None, help="default: work/characters/{woman,man}.png")
    ap.add_argument("--no_refs", action="store_true")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--lora", default=None, help="step-distill adapter: lightx2v | rcm | path (wan_lora.py)")
    ap.add_argument("--lora_scale", type=float, nargs="+", default=[1.0])
    ap.add_argument("--sampler", nargs="+", default=["unipc"], choices=["unipc", "euler"])
    ap.add_argument("--prev", default=None, help="generated clip whose last --overlap frames start this one")
    ap.add_argument("--overlap", type=int, default=0)
    ap.add_argument("--name_suffix", default="")
    ap.add_argument("--priority", type=int, default=5)
    a = ap.parse_args()
    inp = os.path.join(ROOT, "work", "vace", "inputs", a.inputs + ".npz")
    d = np.load(inp)
    beats = [str(b) for b in d["beats"]] if "beats" in d.files else [str(d["beat"])]
    refs = [] if a.no_refs else (a.refs or [os.path.join(ROOT, "work", "characters", f"{w}.png") for w in ("woman", "man")])
    for r in refs:
        assert os.path.exists(r), f"missing reference {r}"
    q = os.path.join(ROOT, "work", "queue_vace")
    os.makedirs(q, exist_ok=True)
    out_dir = os.path.join(ROOT, "work", "vace", "runs", a.tag)
    n = 0
    for g, c, k, f, s, ls, sm in itertools.product(a.guidance, a.cond, a.steps, a.shift, a.seeds, a.lora_scale,
                                                   a.sampler):
        name = f"{a.inputs}_{a.tag}_g{fmt(g)}_c{fmt(c)}_k{k}_f{fmt(f)}_s{s}" + ("_noref" if a.no_refs else "")
        if a.lora:
            name += f"_{os.path.basename(a.lora).split('.')[0][:12]}" + (f"x{fmt(ls)}" if ls != 1 else "")
        if sm != "unipc":
            name += f"_{sm}"
        name += a.name_suffix
        req = dict(name=name, out_dir=out_dir, inputs=inp, refs=refs, prompt=a.prompt or prompt_for(beats), seed=s,
                   guidance=g, conditioning_scale=c, steps=k, shift=f, priority=a.priority, sampler=sm,
                   lora=a.lora, lora_scale=ls, prev=a.prev, overlap=a.overlap,
                   submitted=time.strftime("%Y-%m-%d %H:%M:%S"))
        p = os.path.join(q, name + ".json")
        json.dump(req, open(p + ".tmp", "w"), indent=1)
        os.rename(p + ".tmp", p)
        n += 1
    print(f"queued {n} requests -> {out_dir}")


if __name__ == "__main__":
    main()
