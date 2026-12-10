.PHONY: help dev test lint fmt up down demo replay record fixture wildtrack-annotations \
        wildtrack-fixture wildtrack-homography engine engine-fixture dashboard compare eval \
        wildtrack-video wildtrack-ds-gt engine-latency latency-report \
        lab-check lab-homography lab-gt lab-transit lab-eval \
        ds-build ds-run ds-run-reid ds-run-wildtrack clean
.DEFAULT_GOAL := help

VENV    := .venv
PY      := $(VENV)/bin/python
PIP     := $(VENV)/bin/pip
COMPOSE := docker compose -f docker/compose.yml

FIXTURE ?= tests/fixtures/two_cam_walk.jsonl
OUT     ?= tests/fixtures/recorded.jsonl

help:  ## Liệt kê các target
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

$(VENV):
	python3 -m venv $(VENV)

# ---------- Chạy được trên Mac, không cần GPU ----------

dev: $(VENV)  ## Tạo venv + cài dependencies phía CPU (editable)
	$(PIP) install -q -U pip
	$(PIP) install -q -e ".[dev]"
	@echo "Xong. Kích hoạt bằng: source $(VENV)/bin/activate"

test:  ## Chạy pytest (tự bỏ qua test có mark gpu)
	$(VENV)/bin/pytest

lint:  ## ruff check + kiểm tra format  (LƯU Ý: chỗ chạy chuẩn là venv Python 3.10, CLAUDE.md §2)
	$(VENV)/bin/ruff check src tests eval
	$(VENV)/bin/ruff format --check src tests eval

fmt:  ## Tự động format và sửa lỗi lint sửa được
	$(VENV)/bin/ruff format src tests eval
	$(VENV)/bin/ruff check --fix src tests eval

up:  ## Bật Redis (+ engine, dashboard khi đã có)
	$(COMPOSE) up -d

down:  ## Tắt các service
	$(COMPOSE) down

demo:  ## Demo một lệnh, không GPU/camera: replay tổng hợp + engine + dashboard (http://localhost:8000)
	$(COMPOSE) -f docker/compose.demo.yml up -d --build

fixture:  ## Sinh lại fixture tổng hợp 2 camera
	$(PY) -m tools.make_synthetic_fixture --out $(FIXTURE)

WILDTRACK_DIR ?= data/wildtrack
WILDTRACK_VIDEO_DIR ?= data/wildtrack_video
REID_ONNX     ?= models/reid/osnet_x1_0_market1501.onnx

wildtrack-annotations:  ## Tải annotation + calibration WildTrack (nhỏ; ảnh gốc tải riêng)
	$(PY) -m tools.fetch_wildtrack_annotations --dest $(WILDTRACK_DIR)

wildtrack-fixture:  ## WildTrack -> fixture thật (cần $(WILDTRACK_DIR)/Image_subsets + [reid])
	$(PY) -m tools.wildtrack_to_fixture --wildtrack-dir $(WILDTRACK_DIR) \
		--views 1,4,7 --reid-onnx $(REID_ONNX) --out tests/fixtures/wildtrack_3cam.jsonl

wildtrack-video:  ## WildTrack -> 7 video H.264 cho pipeline DeepStream (chạy trên ut-hpc)
	$(PY) -m tools.wildtrack_to_video --wildtrack-dir $(WILDTRACK_DIR) \
		--out-dir $(WILDTRACK_VIDEO_DIR)

wildtrack-ds-gt:  ## Gán ground-truth cho fixture DeepStream — make wildtrack-ds-gt FIXTURE=...
	$(PY) -m tools.ds_wildtrack_gt --fixture $(FIXTURE) --wildtrack-dir $(WILDTRACK_DIR) \
		--report $(FIXTURE:.jsonl=.gt-report.json)

wildtrack-homography:  ## Hiệu chỉnh homography 7 camera WildTrack từ chú thích
	$(PY) -m tools.calibrate_homography --wildtrack-dir $(WILDTRACK_DIR) \
		--out configs/cameras/homography/wildtrack

DB ?= data/mct.db

engine:  ## Chạy engine liên kết (Redis -> Global ID -> mct:global + SQLite)
	$(PY) -m mct --config configs/mct.yaml --db $(DB) --publish

engine-fixture:  ## Chạy engine trên fixture, không cần Redis — make engine-fixture FIXTURE=...
	$(PY) -m mct --config configs/mct.yaml --source $(FIXTURE) --db $(DB)

dashboard:  ## Mở dashboard ở http://localhost:8000 (đọc Redis + $(DB))
	MCT_DB_PATH=$(DB) $(VENV)/bin/uvicorn dashboard.app:app --port 8000 --reload

LATENCY_LOG ?= data/latency.jsonl

engine-latency:  ## Chạy engine CÓ đo mốc t0..t4 (Redis) — ghi ra $(LATENCY_LOG)
	$(PY) -m mct --config configs/mct.yaml --db $(DB) --publish --latency-log $(LATENCY_LOG)

latency-report:  ## Trung vị/p90/p99 TỪNG ĐOẠN từ $(LATENCY_LOG) — chỗ tìm đuôi trễ
	$(PY) -m tools.latency_report --log $(LATENCY_LOG) --top 5

compare:  ## Đo chênh lệch online vs offline trên fixture — make compare FIXTURE=...
	$(PY) -m eval.compare_online_offline --fixture $(FIXTURE) \
		--homography-dir configs/cameras/homography/wildtrack

replay:  ## Phát lại fixture vào Redis — make replay FIXTURE=...
	$(PY) -m tools.replay_metadata --fixture $(FIXTURE)

record:  ## Ghi Redis stream ra fixture — make record OUT=...
	$(PY) -m tools.record_metadata --out $(OUT)

eval:  ## Chạy TrackEval trên kết quả trong eval/   (M6)
	$(PY) eval/run_trackeval.py

# ---------- Dữ liệu tự thu (M6) — quy trình đầy đủ: docs/m6/README.md ----------

LAB_SESSION ?= s1
LAB_CAMS    ?= cam01 cam02 cam03
LAB_FPS     ?= 25
LAB_GT      := data/fixtures/lab_$(LAB_SESSION)_gt.jsonl

lab-check:  ## Kiểm cấu hình lab TRƯỚC khi thuê GPU — make lab-check LAB_SESSION=s1
	$(PY) -m tools.check_lab_setup --session $(LAB_SESSION) \
		$(if $(wildcard $(LAB_GT)),--gt-fixture $(LAB_GT),)

lab-homography:  ## Hiệu chỉnh homography camera lab từ configs/lab/ground_points.yaml
	$(PY) -m tools.calibrate_homography --points configs/lab/ground_points.yaml \
		--out configs/lab/homography

lab-gt:  ## CVAT (data/cvat/<buổi>/camXX.xml) -> GT MOT + fixture GT — make lab-gt LAB_SESSION=s1
	$(PY) -m tools.cvat_to_mot $(foreach c,$(LAB_CAMS),--annotation $(c)=data/cvat/$(LAB_SESSION)/$(c).xml) \
		--out-dir eval/gt/lab_$(LAB_SESSION) --fixture-out $(LAB_GT) --fps $(LAB_FPS)

lab-transit:  ## Transit time từ GT của đoạn HIỆU CHỈNH — make lab-transit LAB_SESSION=calib
	$(PY) -m tools.estimate_transit --gt-fixture $(LAB_GT) --topology configs/lab/topology.yaml \
		--yaml-out data/lab/transitions_$(LAB_SESSION).suggest.yaml

lab-eval:  ## Chấm 3 lần chạy pipeline của một buổi (thêm biến thể: LAB_EVAL_ARGS="--variant ...")
	$(PY) -m eval.run_lab_eval --config configs/lab/lab.mct.yaml \
		--topology configs/lab/topology.yaml --homography-dir configs/lab/homography \
		--gt-fixture $(LAB_GT) $(foreach n,1 2 3,--run r$(n) data/fixtures/lab_$(LAB_SESSION)_r$(n).jsonl) \
		--work-dir data/lab/eval/$(LAB_SESSION) --fps $(LAB_FPS) $(LAB_EVAL_ARGS)

clean:  ## Xoá venv và cache
	rm -rf $(VENV) .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

# ---------- Chỉ trên máy Ubuntu + GPU NVIDIA ----------

ds-build:  ## Build image DeepStream
	docker build -f docker/deepstream.Dockerfile -t mct-deepstream:dev .

ds-run:  ## Chạy pipeline theo configs/pipeline/streams.yaml
	docker compose -f docker/compose.yml -f docker/compose.gpu.yml up ds-pipeline

ds-run-reid:  ## Chạy 4 luồng CÓ ReID (M3) — đối chứng FPS của streams_multi.yaml
	docker compose -f docker/compose.yml -f docker/compose.gpu.yml run --rm 		ds-pipeline python -m ds_pipeline --config configs/pipeline/streams_reid.yaml --stats

ds-run-wildtrack:  ## Chạy 7 luồng WildTrack CÓ ReID — cần data/wildtrack_video/ (xem file config)
	docker compose -f docker/compose.yml -f docker/compose.gpu.yml run --rm \
		ds-pipeline python -m ds_pipeline --config configs/demo/streams_wildtrack.yaml --stats
