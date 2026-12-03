# -*- coding: utf-8 -*-
"""逐帧核验：原片 ref 片段 vs 生成片段，输出构图/画风差异指标 + 三列对照表。

指标（越低越接近原片）：
  - edge_iou / edge_corr : canny 边缘的重合度（锁构图/景别的核心指标）
  - hist_corr            : 色彩直方图相关（画风/色调）
  - lum_diff             : 亮度均值差
输出：verify_sheets/<shot>.png（原片 | 生成 | 叠加差分），以及控制台指标。

用法: python verify_shot.py s10 [gen_file]
"""
import os, sys, cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

IN = "D:/Temp/qwenwork/ComfyUI/input"
OUT = "D:/Temp/qwenwork/ComfyUI/output"
WORK = os.path.dirname(os.path.abspath(__file__))
SHEET = os.path.join(WORK, "verify_sheets")
os.makedirs(SHEET, exist_ok=True)


def font(size):
    for p in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F = font(16)


def frames(path, n=6, size=(960, 544)):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    idxs = np.linspace(0, total - 1, n).astype(int)
    out = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            fr = np.zeros((size[1], size[0], 3), np.uint8)
        out.append(cv2.resize(fr, size))
    cap.release()
    return out


def canny(fr):
    return cv2.Canny(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), 100, 200)


def metrics(a, b):
    ea, eb = canny(a), canny(b)
    inter = np.logical_and(ea > 0, eb > 0).sum()
    union = np.logical_or(ea > 0, eb > 0).sum()
    iou = inter / max(union, 1)
    # dilated edge correlation: tolerant to small shifts
    ker = np.ones((9, 9), np.uint8)
    da = cv2.dilate(ea, ker)
    db = cv2.dilate(eb, ker)
    tol = (np.logical_and(da > 0, eb > 0).sum() + np.logical_and(db > 0, ea > 0).sum()) / (2 * max((ea > 0).sum(), 1))
    ha = cv2.calcHist([a], [0, 1], None, [32, 32], [0, 256, 0, 256])
    hb = cv2.calcHist([b], [0, 1], None, [32, 32], [0, 256, 0, 256])
    hc = cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL)
    ld = abs(a.mean() - b.mean())
    return iou, tol, hc, ld


def main():
    shot = sys.argv[1].lower()
    gen = sys.argv[2] if len(sys.argv) > 2 else None
    if not gen:
        cand = [f for f in os.listdir(OUT) if f.startswith(f"h3_canny_{shot}") and f.endswith(".mp4")]
        if not cand:
            cand = [f for f in os.listdir(OUT) if f.startswith(f"h3_batch_{shot}_") and f.endswith(".mp4")]
        gen = sorted(cand)[-1] if cand else None
    if not gen or not os.path.exists(os.path.join(OUT, gen)):
        print("NO_GEN_FOUND", gen); return
    ref = os.path.join(IN, f"h3_{shot}_ref.mp4")
    gpath = os.path.join(OUT, gen)
    A, B = frames(ref), frames(gpath)
    print(f"shot={shot} ref={os.path.basename(ref)} gen={gen}")
    n = min(len(A), len(B))
    allm = []
    W, H = 320, 181
    canvas = Image.new("RGB", (W * 3 + 8 * 2, n * (H + 26) + 8), (245, 245, 247))
    d = ImageDraw.Draw(canvas)
    for i in range(n):
        a, b = A[i], B[i]
        m = metrics(a, b)
        allm.append(m)
        d.text((8, i * (H + 26) + 4), f"f{i}: edgeIoU={m[0]:.3f} tolEdge={m[1]:.3f} histCorr={m[2]:.3f} lumDiff={m[3]:.1f}", fill=(30, 30, 34), font=F)
        canvas.paste(Image.fromarray(cv2.cvtColor(a, cv2.COLOR_BGR2RGB)), (8, i * (H + 26) + 26))
        canvas.paste(Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)), (8 + W + 8, i * (H + 26) + 26))
        ov = cv2.addWeighted(a, 0.5, b, 0.5, 0)
        canvas.paste(Image.fromarray(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB)), (8 + (W + 8) * 2, i * (H + 26) + 26))
    p = os.path.join(SHEET, f"{shot}.png")
    canvas.save(p)
    arr = np.array(allm)
    print("MEAN edgeIoU=%.3f tolEdge=%.3f histCorr=%.3f lumDiff=%.1f" % tuple(arr.mean(axis=0)))
    print("saved", p)


if __name__ == "__main__":
    main()
