# vidgen — video demo dọc 1080×1920

Chạy trên CPU, không cần DeepStream: dùng kết quả pipeline đã ghi. Cần `ffmpeg` trong PATH.

```bash
uv venv --python 3.10 ~/.venvs/vidgen      # Windows: python.exe nằm ở Scripts/ thay cho bin/
uv pip install --python ~/.venvs/vidgen/bin/python numpy scipy msgpack pyyaml python-dotenv redis opencv-python-headless pillow
curl -L -o vidgen/fonts/Inter.ttf "https://github.com/google/fonts/raw/main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf"

# 1. Metadata (in ra các đoạn ID sai để cắt)
~/.venvs/vidgen/bin/python vidgen/dump_meta.py --session s2_1 --out data/lab/vidgen/s2_1/meta.jsonl

# 2. Video (--start/--duration để cắt, --music x.mp3, --no-blur để mặt rõ)
~/.venvs/vidgen/bin/python vidgen/run.py \
    --videos data/lab/s2_1/cam01.mp4 data/lab/s2_1/cam02.mp4 data/lab/s2_1/cam03.mp4 \
    --meta data/lab/vidgen/s2_1/meta.jsonl --out data/lab/vidgen/s2_1/mtmct.mp4
```

- Tên file video phải là cam id (`cam01.mp4`…). Đúng 3 camera, bố cục ở `config.yaml`.
- Mặt làm mờ theo mặc định (ground truth + hộp của 3 lần chạy + `blur_zones`). Xem lại cả video trước khi đăng.
- `PEOPLE` là số Global ID engine đã cấp, không phải số người thật: engine gộp nhầm thì số này thấp.
- `sim` là cosine giữa embedding trung bình ở camera nguồn và camera đích.
