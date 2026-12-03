# -*- coding: utf-8 -*-
"""H3 AddGuide route: anchor original first frame (composition lock, zero extra VRAM).

Usage: H3_SHOT=s10 H3_SEED=20261210 python h3_guide_test.py
"""
import json, os, time, urllib.request, urllib.error

HOST = "http://127.0.0.1:8188"
WIDTH, HEIGHT, LENGTH = 960, 544, 39
SHOT = os.environ.get("H3_SHOT", "s10").lower()
SEED = int(os.environ.get("H3_SEED", "20261210"))
GUIDE = os.environ.get("H3_GUIDE", f"h3_{SHOT}_guide0.png")
PREFIX = os.environ.get("H3_PREFIX", f"h3_guide_{SHOT}")

MAN_DESC = (
    "long dark-brown hair in a high ponytail, silver-blue crown ornament, layered robes in "
    "pale sky blue and off-white with navy-blue outer panels, narrow grey-blue sash with a "
    "small gold diamond buckle, dark navy trousers, blue short boots with white toes, holding "
    "a long gold scroll/ruler."
)
WOMAN_DESC = (
    "very long flowing dark-brown hair, pink flower hair ornament and long red ribbons, "
    "off-shoulder white top, pale pink flowing skirt with red edging, red and gold waist sash, "
    "gold bangles, a small red mark on her neck, pink sandals."
)
PROMPT = (
    "subject_definitions:\n"
    "<Subject 1> is the man described in <Picture 1> and <Picture 3>. " + MAN_DESC + "\n"
    "<Subject 2> is the woman described in <Picture 2> and <Picture 4>. " + WOMAN_DESC + "\n"
    "The man is <Subject 1> and the woman is <Subject 2>. Use the exact face, hair, costume and "
    "colours from the reference pictures. Reproduce the exact camera framing, character scale, "
    "positions, poses and background layout of the anchored guide frame and the reference video. "
    "Flat 2D cel animation, clean line art, solid colour blocks, soft watercolour background."
)

wf = {
    "1": {"class_type": "UNETLoader", "inputs": {
        "unet_name": "minimax_h3_ref2va_pruned_nvfp4_convrot_int8.safetensors", "weight_dtype": "default"}},
    "2": {"class_type": "CLIPLoader", "inputs": {
        "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
    "3": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"}},
    "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
    "5": {"class_type": "LoraLoaderModelOnly", "inputs": {
        "model": ["1", 0], "lora_name": "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
        "strength_model": 1.0}},
    "10": {"class_type": "LoadImage", "inputs": {"image": "h3_bai_front.png"}},
    "11": {"class_type": "LoadImage", "inputs": {"image": "h3_du_front.png"}},
    "14": {"class_type": "LoadImage", "inputs": {"image": "h3_bai_official_clean.png"}},
    "15": {"class_type": "LoadImage", "inputs": {"image": "h3_du_official_clean.png"}},
    "12": {"class_type": "LoadVideo", "inputs": {"file": f"h3_{SHOT}_ref.mp4"}},
    "13": {"class_type": "GetVideoComponents", "inputs": {"video": ["12", 0]}},
    "16": {"class_type": "LoadImage", "inputs": {"image": GUIDE}},
    "20": {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {
        "clip": ["2", 0], "vae": ["3", 0], "audio_vae": ["4", 0],
        "prompt": PROMPT, "width": WIDTH, "height": HEIGHT, "length": LENGTH,
        "ref_image_size": "match",
        "ref_images.ref_image_0": ["10", 0], "ref_images.ref_image_1": ["11", 0],
        "ref_images.ref_image_2": ["14", 0], "ref_images.ref_image_3": ["15", 0],
        "ref_videos.ref_video_0": ["13", 0]}},
    # anchor the original first frame at frame 0
    "21": {"class_type": "MiniMaxH3AddGuide", "inputs": {
        "positive": ["20", 0], "vae": ["3", 0], "latent": ["20", 1],
        "image": ["16", 0], "frame_idx": 0}},
    "30": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
    "31": {"class_type": "BasicScheduler", "inputs": {
        "model": ["5", 0], "scheduler": "simple", "steps": 4, "denoise": 1.0}},
    "32": {"class_type": "BasicGuider", "inputs": {"model": ["5", 0], "conditioning": ["21", 0]}},
    "33": {"class_type": "RandomNoise", "inputs": {"noise_seed": SEED}},
    "34": {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["33", 0], "guider": ["32", 0], "sampler": ["30", 0],
        "sigmas": ["31", 0], "latent_image": ["20", 1]}},
    "40": {"class_type": "VAEDecode", "inputs": {"samples": ["34", 0], "vae": ["3", 0]}},
    "41": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["34", 1], "vae": ["4", 0]}},
    "50": {"class_type": "CreateVideo", "inputs": {
        "images": ["40", 0], "audio": ["41", 0], "fps": 24.0}},
    "51": {"class_type": "SaveVideo", "inputs": {
        "video": ["50", 0], "filename_prefix": PREFIX, "format": "auto", "codec": "auto"}},
}

payload = json.dumps({"prompt": wf, "client_id": "h3-guide-local"}).encode("utf-8")
req = urllib.request.Request(HOST + "/prompt", data=payload, headers={"Content-Type": "application/json"})
t0 = time.time()
try:
    resp = urllib.request.urlopen(req, timeout=60)
    result = json.loads(resp.read()); pid = result.get("prompt_id")
    print("SUBMIT_OK", json.dumps(result, ensure_ascii=False)[:500])
except urllib.error.HTTPError as e:
    print("SUBMIT_FAILED", e.code, e.read().decode("utf-8", "replace")[:3000]); raise SystemExit(2)
print("prompt_id =", pid, "at", time.strftime("%Y-%m-%d %H:%M:%S"))
deadline = time.time() + 1800
last = 0
while time.time() < deadline:
    try:
        hist = json.load(urllib.request.urlopen(HOST + "/history/" + pid, timeout=20))
    except Exception as ex:
        print("poll error", ex); time.sleep(10); continue
    if pid in hist:
        st = hist[pid].get("status", {})
        print("DONE status=", st.get("status_str"), "completed=", st.get("completed"), "elapsed=", int(time.time() - t0))
        print("outputs=", json.dumps(hist[pid].get("outputs", {}), ensure_ascii=False)[:900])
        for m in st.get("messages", []):
            if isinstance(m, list) and m[0] in ("execution_error", "execution_interrupted"):
                print("MESSAGE", json.dumps(m, ensure_ascii=False)[:2500])
        break
    el = int(time.time() - t0)
    if el - last >= 60:
        last = el; print("elapsed", el, "s")
    time.sleep(10)
