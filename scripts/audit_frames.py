# -*- coding: utf-8 -*-
"""逐帧审核：原片 ref 片段 vs H3 生成片段，按拍生成对照联系表。
用法: python audit_frames.py
输出: audit_sheets/sheet_A.png ... 每页 4 拍，原片在上、生成在下，各取 5 帧。
"""
import os, cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

IN = "D:/Temp/qwenwork/ComfyUI/input"
OUT = "D:/Temp/qwenwork/ComfyUI/output"
WORK = "C:/Users/23017/WorkBuddy/2026-12-01-10-35-35"
SHEET_DIR = os.path.join(WORK, "audit_sheets")
os.makedirs(SHEET_DIR, exist_ok=True)

SHOTS = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19]
GEN_OVERRIDE = {3: "h3_batch_s03_v2_00001_.mp4"}

NFRAMES = 5          # 每拍每侧抽帧数
CELL_W, CELL_H = 320, 181
LABEL_W = 46
GAP = 8
PAD = 12


def sample(path, n, w, h):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    idxs = np.linspace(0, total - 1, n).astype(int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            fr = np.zeros((h, w, 3), dtype=np.uint8)
        fr = cv2.cvtColor(cv2.resize(fr, (w, h)), cv2.COLOR_BGR2RGB)
        frames.append(fr)
    cap.release()
    return frames, total


def try_font(size):
    for p in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


FONT = try_font(18)
FONT_S = try_font(14)


def build_sheet(group, name):
    rows = len(group)
    width = LABEL_W + NFRAMES * CELL_W + (NFRAMES - 1) * GAP + PAD * 2
    row_h = 2 * CELL_H + GAP + 34  # 两行 + 标题
    height = rows * row_h + PAD * 2
    canvas = Image.new("RGB", (width, height), (245, 245, 247))
    d = ImageDraw.Draw(canvas)
    y = PAD
    for n in group:
        ref = os.path.join(IN, f"h3_s{n:02d}_ref.mp4")
        gen_name = GEN_OVERRIDE.get(n, f"h3_batch_s{n:02d}_00001_.mp4")
        gen = os.path.join(OUT, gen_name)
        if n in (12, 17):
            # 空镜：原片回填，没有生成
            ref = os.path.join(IN, f"h3_s{n:02d}_ref.mp4")
            gen = ref
            tag = "EMPTY-SHOT (原片回填)"
        else:
            tag = ""
        rf, rt = sample(ref, NFRAMES, CELL_W, CELL_H)
        gf, gt = sample(gen, NFRAMES, CELL_W, CELL_H)
        d.text((PAD, y), f"S{n:02d}  原片 {rt}帧 / 生成 {gt}帧 {tag}", fill=(30, 30, 34), font=FONT)
        y += 28
        d.text((PAD, y + 20), "原片", fill=(180, 40, 40), font=FONT_S)
        d.text((PAD, y + CELL_H + GAP + 20), "H3", fill=(40, 80, 180), font=FONT_S)
        for i in range(NFRAMES):
            x = LABEL_W + PAD + i * (CELL_W + GAP)
            canvas.paste(Image.fromarray(rf[i]), (x, y))
            canvas.paste(Image.fromarray(gf[i]), (x, y + CELL_H + GAP))
        y += 2 * CELL_H + GAP + 6
    path = os.path.join(SHEET_DIR, name)
    canvas.save(path)
    print("saved", path, canvas.size)


for gi in range(0, len(SHOTS), 4):
    build_sheet(SHOTS[gi:gi+4], f"sheet_{gi//4+1:02d}.png")
print("done")
