"""python vidgen/run.py --videos cam01.mp4 cam02.mp4 cam03.mp4 --meta meta.jsonl --out mtmct.mp4"""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render import render


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--videos", nargs=3, required=True, help="tên file = cam id (cam01.mp4 ...)")
    p.add_argument("--meta", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--music")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--duration", type=float)
    p.add_argument("--no-blur", action="store_true", help="để mặt rõ (mặc định làm mờ)")
    p.add_argument("--debug-dir", help="lưu 3 khung lúc handoff + 3 khung thường")
    p.add_argument("--config", default=Path(__file__).with_name("config.yaml"), type=Path)
    a = p.parse_args()
    render(a.videos, a.meta, a.out, yaml.safe_load(a.config.read_text(encoding="utf-8")),
           a.start, a.duration, a.music, not a.no_blur, a.debug_dir)  # fmt: skip


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
