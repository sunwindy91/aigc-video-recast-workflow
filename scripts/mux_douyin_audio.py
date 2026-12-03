# -*- coding: utf-8 -*-
"""Replace the generated soundtrack with the Douyin DJ track.

Usage:
  python mux_douyin_audio.py --video <video.mp4> --audio <dj.mp3> --out <final.mp4>
Optional: --start 12.5  (start offset inside the DJ track, seconds)
          --loop        (loop the audio if it is shorter than the video)
"""
import argparse
import json
import subprocess
import sys


def probe_duration(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "json", path])
    return float(json.loads(out)["format"]["duration"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--loop", action="store_true")
    args = ap.parse_args()

    dur = probe_duration(args.video)
    adur = probe_duration(args.audio)
    print(f"video={dur:.3f}s  audio={adur:.3f}s  start={args.start:.2f}s")

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if args.loop:
        cmd += ["-stream_loop", "-1"]
    cmd += ["-i", args.video]
    if args.start > 0:
        cmd += ["-ss", str(args.start)]
    cmd += ["-i", args.audio]
    fade_start = max(0.0, dur - 0.6)
    afilter = (
        f"atrim=duration={dur:.3f},asetpts=PTS-STARTPTS,"
        f"loudnorm=I=-14:TP=-1.5:LRA=11,"
        f"afade=t=in:st=0:d=0.25,afade=t=out:st={fade_start:.3f}:d=0.6"
    )
    cmd += [
        "-map", "0:v:0", "-map", "1:a:0",
        "-filter:a", afilter,
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart", args.out,
    ]
    print("RUN:", " ".join(cmd))
    subprocess.check_call(cmd)
    print("DONE:", args.out)


if __name__ == "__main__":
    sys.exit(main())
