# -*- coding: utf-8 -*-
"""SD1.5 + yx角色LoRA + ControlNet(canny) 逐帧重绘测试。
从原片帧出发（img2img），锁 canny 构图，用 yx_bai/yx_du LoRA 换身份。
零 H3 显存负担，8GB 可跑。

用法: python sd15_recast_test.py
"""
import json, os, time, urllib.request, urllib.error, base64

HOST = "http://127.0.0.1:8188"
IN = "D:/Temp/qwenwork/ComfyUI/input"
OUT = "D:/Temp/qwenwork/ComfyUI/output"

FRAME = os.environ.get("SD_FRAME", "h3_s10_guide0.png")   # 原片帧
CKPT = os.environ.get("SD_CKPT", "v1-5-pruned-emaonly-fp16.safetensors")
LORA = os.environ.get("SD_LORA", "yx_yinian.safetensors")
LORA_STR = float(os.environ.get("SD_LORA_STR", "0.8"))
DENOISE = float(os.environ.get("SD_DENOISE", "0.45"))
CTRL_STR = float(os.environ.get("SD_CTRL_STR", "1.0"))
SEED = int(os.environ.get("SD_SEED", "20261203"))
PREFIX = os.environ.get("SD_PREFIX", "sd15_recast_s10")

POS = os.environ.get("SD_PROMPT", (
    "yx_du, a young woman with very long brown hair, red hair ribbons, pink flower hair "
    "ornaments, off-shoulder white top, pink flowing dress, red and gold sash, "
    "elegant face, (best quality:1.1), detailed eyes, soft cel shading, flat 2D animation style"
))
NEG = "lowres, bad anatomy, worst quality, blurry, 3d render, photorealistic, extra limbs, deformed face"

wf = {
    "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}},
    "2": {"class_type": "LoraLoader", "inputs": {
        "model": ["1", 0], "clip": ["1", 1], "lora_name": LORA,
        "strength_model": LORA_STR, "strength_clip": LORA_STR}},
    "3": {"class_type": "LoadImage", "inputs": {"image": FRAME}},
    "4": {"class_type": "ImageScale", "inputs": {
        "image": ["3", 0], "upscale_method": "lanczos", "width": 768, "height": 432, "crop": "disabled"}},
    "5": {"class_type": "LoadImage", "inputs": {"image": os.environ.get("SD_CANNY_IMG", "s10_bg_canny.png")}},
    "6": {"class_type": "ControlNetLoader", "inputs": {
        "control_net_name": "control_v11p_sd15_canny_fp16.safetensors"}},
    "7": {"class_type": "ControlNetApplyAdvanced", "inputs": {
        "positive": ["10", 0], "negative": ["11", 0], "control_net": ["6", 0],
        "image": ["5", 0], "strength": CTRL_STR, "start_percent": 0.0, "end_percent": 1.0}},
    "10": {"class_type": "CLIPTextEncode", "inputs": {"text": POS, "clip": ["2", 1]}},
    "11": {"class_type": "CLIPTextEncode", "inputs": {"text": NEG, "clip": ["2", 1]}},
    "12": {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["1", 2]}},
    "13": {"class_type": "KSampler", "inputs": {
        "model": ["2", 0], "seed": SEED, "steps": 25, "cfg": 6.0,
        "sampler_name": "euler", "scheduler": "normal", "denoise": DENOISE,
        "positive": ["7", 0], "negative": ["7", 1], "latent_image": ["12", 0]}},
    "14": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["1", 2]}},
    "15": {"class_type": "SaveImage", "inputs": {"images": ["14", 0], "filename_prefix": PREFIX}},
}

payload = json.dumps({"prompt": wf, "client_id": "sd15-recast"}).encode("utf-8")
req = urllib.request.Request(HOST + "/prompt", data=payload, headers={"Content-Type": "application/json"})
t0 = time.time()
try:
    resp = urllib.request.urlopen(req, timeout=60)
    result = json.loads(resp.read()); pid = result.get("prompt_id")
    print("SUBMIT_OK", json.dumps(result, ensure_ascii=False)[:600])
except urllib.error.HTTPError as e:
    print("SUBMIT_FAILED", e.code, e.read().decode("utf-8", "replace")[:3000]); raise SystemExit(2)
print("prompt_id =", pid)
deadline = time.time() + 900
last = 0
while time.time() < deadline:
    try:
        hist = json.load(urllib.request.urlopen(HOST + "/history/" + pid, timeout=20))
    except Exception as ex:
        print("poll error", ex); time.sleep(5); continue
    if pid in hist:
        st = hist[pid].get("status", {})
        print("DONE status=", st.get("status_str"), "elapsed=", int(time.time() - t0))
        print("outputs=", json.dumps(hist[pid].get("outputs", {}), ensure_ascii=False)[:900])
        for m in st.get("messages", []):
            if isinstance(m, list) and m[0] in ("execution_error", "execution_interrupted"):
                print("MESSAGE", json.dumps(m, ensure_ascii=False)[:2500])
        break
    el = int(time.time() - t0)
    if el - last >= 30:
        last = el; print("elapsed", el, "s")
    time.sleep(5)
