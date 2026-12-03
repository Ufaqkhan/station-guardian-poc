"""Full-body reference images of the two synthetic characters (Z-Image-Turbo text-to-image).

  python scripts/make_character.py --who man woman --seeds 1 2 3 4 --device cpu
Writes work/characters/<who>_s<seed>.png (768x1344) and work/characters/sheet.jpg. Pick one per character and copy it
to work/characters/<who>.png (the reference VACE uses).
"""
import argparse
import os
import time

import torch
from PIL import Image, ImageDraw

from cast import SHEET
from sg_paths import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--who", nargs="+", default=["man", "woman"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--height", type=int, default=1344)
    ap.add_argument("--steps", type=int, default=9)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=48)
    a = ap.parse_args()
    out = os.path.join(ROOT, "work", "characters")
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(a.threads)
    from diffusers import ZImagePipeline

    pipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", torch_dtype=torch.bfloat16).to(a.device)
    tiles = []
    for who in a.who:
        for s in a.seeds:
            t0 = time.time()
            g = torch.Generator(a.device).manual_seed(s)
            img = pipe(prompt=SHEET[who], height=a.height, width=a.width, num_inference_steps=a.steps,
                       guidance_scale=0.0, generator=g).images[0]
            img.save(os.path.join(out, f"{who}_s{s}.png"))
            tiles.append((f"{who}_s{s}", img))
            print(f"saved {who}_s{s} in {time.time() - t0:.0f}s", flush=True)
    tw, th = 288, 504
    sheet = Image.new("RGB", (tw * len(tiles), th + 24), "white")
    for i, (name, img) in enumerate(tiles):
        sheet.paste(img.resize((tw, th), Image.LANCZOS), (i * tw, 24))
        ImageDraw.Draw(sheet).text((i * tw + 6, 4), name, fill="black")
    sheet.save(os.path.join(out, "sheet.jpg"), quality=90)
    print("sheet", os.path.join(out, "sheet.jpg"))


if __name__ == "__main__":
    main()
