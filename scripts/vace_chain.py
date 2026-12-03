"""Generate the whole 90 s timeline as a chain of overlapping VACE windows, with an automatic pick between seeds.

  setsid nohup $SG_PY scripts/vace_chain.py --tag full1 --hold 1080 1152 > logs/chain_full1.log 2>&1 &
Runs on the login node (CPU only): it writes requests into work/queue_vace (a VACE worker must be running), waits for
the clips, scores them (vace_score.py) and picks one per window. Each pick is then colour-corrected per garment
(vace_colorfix.py: chained windows drift towards brighter, more saturated clothes) and every window starts from the
last frames of the previous window's CORRECTED pick (request prev/overlap): continuous video, no compounding drift. Resumable: the state is
work/vace/chains/<tag>/state.json; finished windows are never redone. At the end the picks are stitched into
work/vace/chains/<tag>/<tag>_stitched.mkv (vace_join.py).

Windows: 81 frames (5 s) starting every 72 frames (9-frame overlap); the last one is moved back to end exactly at
frame 1440 (18-frame overlap). Per window the prompt names the people present and the script lines of the beats it
covers (at least 8 frames of a beat); A01 has only the woman, so it gets only her reference image.

--hold T0 ...   wait before these windows until work/vace/chains/<tag>/overrides.json names their inputs
                (used to swap in edited driving poses, e.g. the A15 shove).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import cast  # noqa: E402
import story  # noqa: E402
from sg_paths import ROOT  # noqa: E402

RECIPE = dict(lora="lightx2v", lora_scale=1.0, sampler="euler", steps=6, guidance=2.0, shift=5.0,
              conditioning_scale=1.0)
N, STRIDE, TOTAL = 81, 72, 1440
SAFE_TWO = ("Both are adults. Nothing sexual: their faces never touch, no kissing, no groping. No weapons, no injuries, "
            "no other people. Natural, realistic human motion and anatomy, like ordinary commuters: whoever sits on the "
            "bench sits upright with both feet on the ground, nobody lies down or reclines along the bench. Both people "
            "stay fully visible and keep the same clothes, hair and faces throughout: the man always wears the "
            "mustard-yellow sweater with the navy band, the woman always wears the pale-blue sweater.")
SAFE_ONE = ("She is an adult. No other people. Natural, realistic human motion and anatomy; she stays fully visible and "
            "keeps the same clothes, hair and face throughout.")


def windows():
    t0s = list(range(0, TOTAL - N + 1, STRIDE))
    if t0s[-1] + N < TOTAL:
        t0s.append(TOTAL - N)
    return t0s


def beats_in(t0, n=N, min_frames=8):
    ids = [b["id"] for b in story.BEATS]
    cnt = {}
    for T in range(t0, t0 + n):
        cnt[ids[T // 80]] = cnt.get(ids[T // 80], 0) + 1
    return [b for b in ids if cnt.get(b, 0) >= min_frames]


def _worker_default_neg():
    """vace_worker.DEFAULT_NEG, read from its source (importing the worker would load torch/diffusers)."""
    import ast
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "vace_worker.py")).read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "DEFAULT_NEG":
            return ast.literal_eval(node.value)
    raise RuntimeError("DEFAULT_NEG not found in vace_worker.py")


def negative_for(beats):
    """The worker's default negative prompt plus any beat's own `neg` words (r3: the grab must not read as a
    handshake); None when no beat adds any, so the worker keeps its default."""
    allb = {x["id"]: x for x in story.BEATS}
    extra = list(dict.fromkeys(allb[b]["neg"] for b in beats if allb[b].get("neg")))   # once each
    return (_worker_default_neg() + ", " + ", ".join(extra)) if extra else None


def prompt_for(beats, man_look="man"):
    man = any(b != "A01" for b in beats)
    allb = {x["id"]: x for x in story.BEATS}
    parts, cues = [], set()
    for b in beats:                                     # a beat's cue (prompt only, e.g. who sits where) once per prompt
        c = allb[b].get("cue", "")
        parts.append(((c + " ") if c and c not in cues else "") + allb[b]["see"])
        cues.add(c)
    see = " Then: ".join(parts)
    if man:
        people = ("On the platform are two people: a woman, " + cast.LOOK["woman"] + "; and a man, " + cast.LOOK[man_look]
                  + ". ")
    else:
        people = "On the platform there is one person: a woman, " + cast.LOOK["woman"] + ". "
    return story.CAMERA + people + see + " " + (SAFE_TWO if man else SAFE_ONE), man


def load_json(p, default):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return default


def save_json(obj, p):
    json.dump(obj, open(p + ".tmp", "w"), indent=1)
    os.replace(p + ".tmp", p)


def submit(req, queue):
    p = os.path.join(queue, req["name"] + ".json")
    save_json(req, p)


def wait_for(cands, queue, poll=20):
    """Block until every candidate has its output json (done) or its request sits in queue/failed."""
    while True:
        status = {}
        for c in cands:
            if os.path.exists(c["mkv"][:-4] + ".json") and os.path.exists(c["mkv"]):
                status[c["name"]] = "done"
            elif any(f.endswith("__" + c["name"] + ".json") for f in os.listdir(os.path.join(queue, "failed"))):
                status[c["name"]] = "failed"
        if len(status) == len(cands):
            return status
        time.sleep(poll)


def join_ratio(prev_mkv, cand_mkv, k, ctx=6):
    """Frame-to-frame change across the join (prev's last frame -> candidate's first new frame) inside the people
    region, relative to the LOCAL motion: the median of the ctx steps before it (prev) and after it (candidate).
    ~1 = the join moves like the action around it; a pop or a pose jump gives >2."""
    from assemble import read_frames
    from vace_join import people_mask, step_change
    p, c = read_frames(prev_mkv), read_frames(cand_mkv)
    mp, mc = people_mask(prev_mkv, len(p)), people_mask(cand_mkv, len(c))
    seq = np.concatenate([p[-ctx - 1:], c[k:k + ctx + 1]])
    ms = np.concatenate([mp[-ctx - 1:], mc[k:k + ctx + 1]])
    ch = step_change(seq, ms)
    j = ctx                                   # step from p[-1] to c[k]
    local = np.delete(ch, j)
    return float(ch[j] / max(np.median(local), 1e-3))


def pick_score(row, jr):
    """Higher is better: pose match, minus identity swaps, colour error, flicker and a visible join."""
    s = row["pck"] - 0.6 * row["swap"]
    if row.get("dE_woman") is not None:
        s -= 0.004 * row["dE_woman"]
    if row.get("dE_man") is not None:                  # his sweater turning her colour (v5 w9) is a swap too
        s -= 0.004 * row["dE_man"] + (0.5 if row["dE_man"] > 30 else 0.0)
    if row.get("flicker") is not None:
        s -= 0.05 * max(0.0, row["flicker"] - 4.0)
    if jr is not None:
        s -= 0.1 * max(0.0, jr - 1.5)
    return round(float(s), 4)


def fix_previous(state, j, tag, sp):
    """Colour-correct window j's pick (vace_colorfix.py); the corrected clip seeds window j+1 (no compounding drift)."""
    import vace_colorfix
    w = state["windows"][j]
    cc, off = vace_colorfix.correct(tag, j, w["pick"]["mkv"], w["beats"])
    w["pick"].update(mkv_cc=cc, cc_offset_mean=off)
    save_json(state, sp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--hold", type=int, nargs="*", default=[])
    ap.add_argument("--only", type=int, default=None, help="stop after this many windows (testing)")
    ap.add_argument("--priority", type=int, default=1, help="queue priority of this chain's requests (lower first)")
    ap.add_argument("--man_look", default="man", help="cast.LOOK key for the man (v4: man2, white British)")
    ap.add_argument("--man_ref", default="man.png", help="his reference image in work/characters/")
    ap.add_argument("--story", default="v1", choices=["v1", "v5"], help="v5: re-staged story (scripts/v5/story_v5.py) "
                    "and its authored driving poses (work/vace/inputs/V5_T<t0>.npz)")
    a = ap.parse_args()
    if a.story == "v5":
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "v5"))
        import story_v5
        story.BEATS = story_v5.BEATS          # prompt_for() and beats_in() read story.BEATS
        import vace_colorfix
        vace_colorfix.SEATED_BEATS = {f"A{k:02d}" for k in range(1, 12)}   # v5: she stands up in A12
    import vace_pose
    import vace_score

    base = os.path.join(ROOT, "work", "vace", "chains", a.tag)
    queue = os.path.join(ROOT, "work", "queue_vace")
    for d in (base, os.path.join(queue, "failed")):
        os.makedirs(d, exist_ok=True)
    sp = os.path.join(base, "state.json")
    state = load_json(sp, dict(tag=a.tag, recipe=RECIPE, seeds=a.seeds, windows=[]))
    t0s = windows()
    if not state["windows"]:
        state["windows"] = [dict(i=i, t0=t, overlap=0 if i == 0 else t0s[i - 1] + N - t, beats=beats_in(t))
                            for i, t in enumerate(t0s)]
        save_json(state, sp)
    model = vace_pose.load()
    chars = os.path.join(ROOT, "work", "characters")
    refs_lab = {w: vace_score.ref_colour(model, os.path.join(chars, f)) for w, f in (("woman", "woman.png"),
                                                                                    ("man", a.man_ref))}
    import cv2
    plate = cv2.cvtColor(cv2.imread(os.path.join(vace_score.POC, "work", "plates", "plate.png")), cv2.COLOR_BGR2RGB)
    done = 0
    for w in state["windows"]:
        if w.get("pick"):
            continue
        if a.only is not None and done >= a.only:
            break
        i, t0 = w["i"], w["t0"]
        if i > 0 and not state["windows"][i - 1]["pick"].get("mkv_cc"):
            fix_previous(state, i - 1, a.tag, sp)
        prev = state["windows"][i - 1]["pick"]["mkv_cc"] if i > 0 else None
        ov_path = os.path.join(base, "overrides.json")
        while t0 in a.hold and str(t0) not in load_json(ov_path, {}):
            print(f"window {i} (T{t0}) on hold: waiting for overrides.json", flush=True)
            time.sleep(60)
        default = f"V5_T{t0:04d}" if a.story == "v5" else f"T{t0:04d}_n{N}_sil21"
        inp_name = load_json(ov_path, {}).get(str(t0), default)
        inp = os.path.join(ROOT, "work", "vace", "inputs", inp_name + ".npz")
        assert os.path.exists(inp), f"missing inputs {inp}: build them with vace_inputs.py --t0 {t0}"
        prompt, man = prompt_for(w["beats"], a.man_look)
        refs = [os.path.join(chars, "woman.png")] + ([os.path.join(chars, a.man_ref)] if man else [])
        out_dir = os.path.join(base, f"w{i:02d}")
        cands = w.get("cands") or []
        if not cands:
            for s in a.seeds:
                name = f"{a.tag}_w{i:02d}_T{t0:04d}_s{s}"
                for ext in (".mkv", ".mp4", ".json", "_sheet.jpg", "_cc.mkv", "_cc.mp4", "_cc.json", "_cc_inst.npz"):
                    old = os.path.join(out_dir, name + ext)          # stale output of an earlier run: move aside
                    if os.path.exists(old):
                        os.makedirs(os.path.join(out_dir, "stale"), exist_ok=True)
                        os.replace(old, os.path.join(out_dir, "stale", f"{int(time.time())}_{name}{ext}"))
                neg = negative_for(w["beats"])
                req = dict(name=name, out_dir=out_dir, inputs=inp, refs=refs, prompt=prompt, seed=s, priority=a.priority,
                           prev=prev, overlap=w["overlap"], submitted=time.strftime("%Y-%m-%d %H:%M:%S"), **RECIPE,
                           **({"negative_prompt": neg} if neg else {}))
                submit(req, queue)
                cands.append(dict(name=name, seed=s, mkv=os.path.join(out_dir, name + ".mkv")))
            w.update(cands=cands, inputs=inp_name, prompt=prompt, refs=refs, prev=prev)
            save_json(state, sp)
            print(f"window {i} (T{t0}, beats {w['beats']}): queued seeds {a.seeds}", flush=True)
        status = wait_for(cands, queue)
        cache = {}
        for c in cands:
            if status[c["name"]] != "done":
                c["failed"] = True
                continue
            row, _ = vace_score.score_clip(model, c["mkv"], refs_lab, plate, cache)
            jr = join_ratio(prev, c["mkv"], w["overlap"]) if prev else None
            c.update(row={k: row[k] for k in ("pck", "swap", "dE_woman", "dE_man", "flicker", "seam", "gen_s")},
                     join=jr, score=pick_score(row, jr))
        ok = [c for c in cands if not c.get("failed")]
        assert ok, f"every candidate of window {i} failed: see {queue}/failed"
        best = max(ok, key=lambda c: c["score"])
        w["pick"] = dict(name=best["name"], mkv=best["mkv"], seed=best["seed"], score=best["score"])
        save_json(state, sp)
        print(f"window {i} (T{t0}): " + "; ".join(f"s{c['seed']} score {c.get('score')} pose {c.get('row', {}).get('pck')} "
                                                  f"join {c.get('join') and round(c['join'], 2)}" for c in cands)
              + f" -> pick s{best['seed']}", flush=True)
        done += 1
    if all(w.get("pick") for w in state["windows"]) and not state["windows"][-1]["pick"].get("mkv_cc"):
        fix_previous(state, len(state["windows"]) - 1, a.tag, sp)
    if all(w.get("pick") for w in state["windows"]):
        import subprocess
        out = os.path.join(base, "stitched", f"{a.tag}_stitched")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "vace_join.py"), out]
                       + [w["pick"]["mkv_cc"] for w in state["windows"]], check=True)
        print("chain complete:", out + ".mkv", flush=True)


if __name__ == "__main__":
    main()
