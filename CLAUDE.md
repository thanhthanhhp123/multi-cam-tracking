# CLAUDE.md

Hướng dẫn làm việc trong repo này. Đọc trước khi sửa bất kỳ file nào. Luôn trả lời bằng tiếng Việt, không trả lời bằng tiếng Anh trừ khi có yêu cầu.

## 1. Bài toán

Hệ thống **MTMCT** (Multi-Target Multi-Camera Tracking): theo dõi người qua 3–4 camera IP,
gán **Global ID** nhất quán khi người đó di chuyển xuyên camera — cả cặp có vùng nhìn chồng lấn
(overlap) lẫn không chồng lấn (non-overlap). Nền tảng: NVIDIA DeepStream.

Đề cương đầy đủ (7 chương, tiếng Việt): `docs/DoAn_MultiCameraTracking_DeepStream.docx`.
Đây là **đồ án tốt nghiệp** — mọi quyết định kỹ thuật phải giải thích được trong báo cáo,
và mọi con số phải đo được lại. Ưu tiên đơn giản + đo được hơn là tối ưu cực đại.

Đóng góp kỹ thuật chính = **module liên kết đa camera** (`src/mct/`), không phải pipeline DeepStream.
Detector và Re-ID dùng model có sẵn (fine-tune nếu cần), không train from scratch.

**Nguyên tắc quy trình** (rút ra 2026-09-28, sau 28 phiên, xem `docs/worklog/2026-09-28-29-*`):
1. **Tách lỗi theo tầng TRƯỚC khi tối ưu bất kỳ tầng nào.** Tầng gồm: detector, tracker đơn
   camera và liên kết. Đồ án đã tinh chỉnh `src/mct` nhiều phiên trước khi đo được rằng phần lớn
   điểm mất nằm ở đầu vào.
2. **Tầng nào không phải đóng góp thì dùng model/hệ tốt nhất có sẵn**, và phải so với nó trước khi
   chốt. Lý do "không fine-tune" chỉ trả lời câu *có fine-tune không*, không trả lời câu *chọn model
   nào*.
3. **Quét tài liệu và dựng baseline có sẵn trước khi chốt một thành phần.** Baseline cho phần
   camera chồng lấn là MV3DT của NVIDIA (mục 7).

## 2. Ràng buộc môi trường — ĐỌC KỸ

> **2026-09-10: `ut-hpc` ĐÃ MẤT — tài khoản cụm bị khoá.** Cột `ut-hpc` trong bảng dưới và
> mọi mục `ut-hpc` ở §11 giờ là ngữ cảnh lịch sử. Test/lint chuyển về venv Python 3.10 trên
> máy dev (xem ngay dưới bảng). Fixture WildTrack của pipeline thật (`ds_wildtrack_7cam*`)
> mất theo cụm, nhưng ĐÃ SINH LẠI trên `vast-gpu` ở phiên 22 và đang nằm ở `data/fixtures/` trên
> máy dev (gitignored; dùng lại ở các phiên 24–33).
> Chỗ fine-tune ở M6 (nếu cần) CHƯA CHỐT.

Có ba máy, mỗi máy một vai trò. Đừng gộp việc của máy này sang máy khác.

| | máy dev (hiện tại: Windows) | `ut-hpc` (train/fine-tune + test) | `vast-gpu` (chạy pipeline, thuê khi cần) |
|---|---|---|---|
| Phần cứng | Windows 11, không GPU NVIDIA dùng được cho DeepStream (repo giai đoạn đầu dev trên Apple M1) | Cụm SLURM ĐH Twente. Partition mở cho mọi account: `main-gpu` (26 node, A40 46GB / L40 48GB / Lovelace). `students` chỉ có 1 node `hpc-node08` | GPU rời thuê trên Vast.ai, IP/cấu hình đổi mỗi lần thuê |
| OS | Windows 11 (Git Bash + PowerShell) | Ubuntu 22.04.5 LTS | tuỳ instance lúc thuê — kiểm tra lại mỗi lần |
| Cách vào | local | `ssh ut-hpc`, việc nặng qua `sbatch --partition=main-gpu` — **không chạy trên head node**, và **node tính toán không có Internet**, xem mục "Cạm bẫy" | `ssh vast-gpu` (đổi `HostName`/`Port` trong `~/.ssh/config` mỗi lần thuê mới) |
| Container | — | Không cần: conda env trong `$HOME` chạy được GPU trên node tính toán (đã đo). Có `module load singularity/3.9.5` làm dự phòng, không có Docker | Docker (kiểm tra lại — tuỳ image Vast.ai) |
| Dùng để | soạn `src/common`, `src/mct`, `src/dashboard`, `src/tools`, `eval/`, `tests/` | **chạy `pytest`/`ruff`** (xem dưới); xuất ONNX; fine-tune trên dữ liệu tự thu ở M6 nếu đo được domain gap (KHÔNG fine-tune trên COCO/Market-1501/MSMT17, xem §9) | `src/ds_pipeline` — pipeline DeepStream thật, đo FPS/độ trễ end-to-end |
| KHÔNG chạy được | `src/ds_pipeline` | `src/ds_pipeline` (không có nvstreammux/DeepStream runtime, chỉ có CUDA/TensorRT để train) | — |

Quy trình thao tác chi tiết trên `ut-hpc` (SSH, `sbatch`, module load...) đóng gói trong skill
`.claude/skills/ut-hpc/` — đọc trước khi thao tác lần đầu, đừng đoán cú pháp.

**Chạy test và lint bằng venv Python 3.10 trên máy dev** (chốt 2026-09-10, thay cho
`ut-hpc` đã mất). Python hệ thống của máy dev là 3.13, trong khi repo nhắm 3.10 — test chạy
bằng 3.13 không bao giờ bắt được vi phạm quy tắc phiên bản. Nên dùng một venv 3.10 riêng
dựng bằng `uv` (tự tải CPython 3.10, không đụng Python hệ thống), NHẸ như `venv-test` cũ
trên cụm (numpy/scipy/msgpack/redis/PyYAML/dotenv/pytest/ruff/fastapi, không có torch):

```bash
# dựng một lần
uv venv --python 3.10 ~/.venvs/mct-test
uv pip install --python ~/.venvs/mct-test/Scripts/python.exe numpy scipy msgpack PyYAML \
    python-dotenv redis pytest pytest-asyncio ruff fastapi httpx jinja2 "uvicorn[standard]"
# mỗi lần (Linux/macOS: bin/ thay cho Scripts/)
PYTHONPATH=src ~/.venvs/mct-test/Scripts/python.exe -m pytest -q
~/.venvs/mct-test/Scripts/ruff.exe check src tests eval
~/.venvs/mct-test/Scripts/ruff.exe format --check src tests eval
```

Bản vá là 3.10.20 chứ không phải 3.10.12 của container DeepStream 7.1 — cùng nhánh 3.10 nên
bắt được đúng loại vi phạm cần bắt (cú pháp/thư viện chỉ có từ 3.11 trở lên).

`vast-gpu` là **thuê theo phiên, không thường trực** — instance bị huỷ khi ngừng thuê, IP đổi
mỗi lần thuê lại. Đừng giả định nó đang chạy; luôn xác minh (`ssh vast-gpu echo ok`) trước khi
dùng, và đừng để job chạy quên trên đó (tính tiền theo giờ).

**Mọi lệnh chạy trên `vast-gpu` — kể cả `ssh vast-gpu echo ok` để kiểm tra — phải hỏi xác nhận
người dùng trước khi thực thi.** Máy này tính phí theo giờ; ngay cả một lệnh "chỉ để kiểm tra"
cũng có thể đánh thức billing nếu instance đang tắt hoặc tình cờ khởi động lại. Áp dụng cho
`make ds-build`, `make ds-run`, và mọi thao tác đánh dấu "Trên máy GPU" ở mục 12.

**DeepStream không chạy trên macOS, và không chạy trên `ut-hpc` (không có DeepStream runtime,
chỉ dùng để train).** Đừng đề xuất chạy `src/ds_pipeline` ở hai nơi đó, đừng cài `pyds`/`tensorrt`
vào venv của máy dev, và đừng viết test cần GPU mà không đánh dấu skip.

### Quy tắc bất biến (vi phạm = hỏng cả quy trình dev)

1. **`src/common/`, `src/mct/`, `src/dashboard/`, `src/tools/`, `eval/` TUYỆT ĐỐI không được
   `import pyds`, `import gi` (GStreamer), `tensorrt`, `cuda`, hay bất kỳ thứ gì cần GPU.**
   Chỉ `src/ds_pipeline/` được phép. Có test tự động canh điều này (`tests/test_no_gpu_imports.py`).
2. Ranh giới giữa hai bên là **schema message trong `src/common/schema.py`** — không có kênh nào khác.
   Đổi schema là breaking change: phải cập nhật cả producer, consumer, và fixtures cùng lúc.
3. Mọi thứ chạy được ngoài máy GPU phải test được bằng **fixture ghi sẵn**, không cần Redis thật
   cũng không cần GPU. Fixture nằm ở `tests/fixtures/*.jsonl`.
4. **Nhắm Python 3.10** (bằng phiên bản trong container DeepStream 7.x / Ubuntu 22.04).
   Máy dev đang có 3.13 — không dùng cú pháp/thư viện chỉ có từ 3.11 trở lên trong code dùng
   chung; test chạy bằng venv 3.10 (`~/.venvs/mct-test`) mới là chỗ bắt được vi phạm.
5. **Trọng số model không đi qua git** — nằm ở `models/` (gitignored), rsync/scp sang
   `vast-gpu` khi cần chạy pipeline. (Trước 2026-09-10 quy tắc là "train trên `ut-hpc`,
   `vast-gpu` không bao giờ train". `ut-hpc` đã mất; chỗ fine-tune ở M6, nếu cần, CHƯA CHỐT.)

## 3. Kiến trúc

Ba tầng, tách rời qua Redis Streams:

```
[Camera IP / video file]
   │ RTSP
   ▼
┌──────────────────────────── src/ds_pipeline/ (máy GPU, trong Docker) ────────────────────────────┐
│ nvurisrcbin → nvstreammux → nvinfer(PGIE: YOLO11→TensorRT) → nvtracker(NvDCF + ReID) → pad probe │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
   │ XADD mct:frames   (msgpack: bbox + local_track_id + embedding + timestamp)
   ▼
┌── Redis Streams ──┐   ← ranh giới duy nhất. Ghi lại được → replay được → dev không cần GPU.
└───────────────────┘
   │ XREADGROUP
   ▼
┌────────────────  src/mct/ (chạy đâu cũng được, không cần GPU) ─────────────┐
│ tracklet builder → gallery → affinity (cosine + spatio-temporal + homography) │
│                  → Hungarian → gán Global ID → SQLite                        │
└──────────────────────────────────────────────────────────────────────────────┘
   │ XADD mct:global + ghi SQLite
   ▼
src/dashboard/ (FastAPI + WebSocket): sơ đồ camera, vị trí hiện tại, tra cứu hành trình theo Global ID
```

**Vì sao tách bằng Redis Streams:** cho phép ghi lại luồng metadata thật từ máy GPU một lần,
rồi phát lại trên máy dev để phát triển và tinh chỉnh module liên kết đa camera — phần chiếm
tuần 11–13 và là đóng góp chính của đồ án — mà không cần ngồi cạnh máy GPU. Redis kiêm luôn
state store và persistence (replay được khi consumer chết).

## 4. Cấu trúc thư mục

```
configs/
  pipeline/      nvinfer/nvtracker config (.txt/.yml) + streams.yaml (danh sách nguồn camera)
  cameras/       topology.yaml (đồ thị camera + transit time), homography/<cam>.yaml
  demo/          cấu hình cho dataset MƯỢN (WildTrack) — tách khỏi cấu hình hệ thống thật
  lab/           dữ liệu TỰ THU (M6): topology, ground_points, streams_lab, lab.mct — bản mẫu
                 `status: template` cho tới khi đo thật; quy trình ở docs/m6/README.md
  mct.yaml       tham số association engine (ngưỡng, cửa sổ thời gian, trọng số)
src/
  common/        schema.py, streams.py (wrapper Redis), config.py, logging.py   ← dùng chung, KHÔNG GPU
  ds_pipeline/   builder.py, probes.py, reid_meta.py, sink.py                   ← CHỈ máy GPU
  mct/           tracklet.py, gallery.py, affinity.py, associator.py,
                 topology.py, homography.py, store.py
  dashboard/     app.py, live.py, static/, templates/
  tools/         replay_metadata.py, record_metadata.py, rtsp_sim.py, record_rtsp.py,
                 calibrate_homography.py, cvat_to_mot.py, export_trackeval.py
eval/            run_trackeval.py, gt/ (ground-truth MOT format + bảng global_id)
tests/           fixtures/*.jsonl + test_*.py
docker/          deepstream.Dockerfile, compose.yml (máy dev), compose.gpu.yml (máy GPU)
data/ models/    .gitignore — video, ảnh, weights, .onnx, .engine KHÔNG commit
docs/            đề cương + worklog/ (nhật ký từng phiên) + adr/ (quyết định kiến trúc lớn)
```

Mỗi package dưới `src/` chạy được bằng `python -m <tên>` (có `__main__.py`).

## 5. Contract dữ liệu — chốt một lần, đừng tự ý đổi

Định nghĩa duy nhất ở `src/common/schema.py` (dataclass + hàm encode/decode).

**Redis keys**
- `mct:frames` — metadata từ pipeline. Consumer group `mct-engine`. `MAXLEN ~ 100000`.
- `mct:global` — cập nhật Global ID cho dashboard. `MAXLEN ~ 10000`.

**Định dạng wire:** msgpack, embedding là raw bytes float32 (JSON làm phình ~3x và mất độ chính xác).
**Định dạng fixture:** JSONL, embedding base64 — để đọc/soạn tay được khi viết test.
Cả hai đi qua cùng bộ hàm encode/decode trong `schema.py`.

**Quy ước bắt buộc:**
- `bbox` = `[x, y, w, h]` pixel, gốc trên-trái, **theo độ phân giải gốc của camera**.
  DeepStream trả `rect_params` theo toạ độ của `nvstreammux` → **phải scale ngược lại** trong probe.
  Đây là nguồn bug kinh điển; kiểm tra lại mỗi khi đổi `streammux width/height`.
- `ts_ms` = epoch milliseconds (int). Giữ **cả** `frame_pts_ns` (PTS của GStreamer, để đồng bộ nội bộ)
  và `ts_ms` (wall clock từ NTP, để so khớp xuyên camera). Ràng buộc thời gian dùng `ts_ms`.
- `embedding` = float32, **L2-normalize ngay tại producer**, số chiều cố định.
  Ghi `embed_dim` vào header message (OSNet=512; model re-id kèm DeepStream `resnet50_market1501`=256).
- `cam_id` = string ổn định (`cam01`…), khớp với key trong `configs/cameras/topology.yaml`.
  Không dùng index của streammux — index đổi khi bật/tắt camera.
- `local_track_id` chỉ duy nhất trong phạm vi một camera. Khoá toàn cục = `(cam_id, local_track_id)`.

## 6. Thuật toán liên kết đa camera (`src/mct/`)

Chạy theo cửa sổ (mặc định 1s). Với mỗi tracklet cục bộ vừa cập nhật/kết thúc ở camera `c` tại `t`:

1. **Query embedding** = trung bình có trọng số của top-k embedding có confidence cao nhất
   của tracklet (bỏ crop mờ/bị che), rồi L2-normalize. Không dùng embedding của frame cuối.
2. **Lọc ứng viên** trong tập `GlobalTrack`:
   - loại bỏ track có tracklet khác ở chính camera `c` **trùng khoảng thời gian** với
     tracklet đang xét (ràng buộc loại trừ). Là mệnh đề *đồng thời*, không phải "vừa mới
     thấy ở đó": hai tracklet NỐI TIẾP nhau ở một camera chính là hình dạng của một lần
     tracker đổi id, và ghép chúng lại là việc engine phải làm được (`docs/worklog/2026-09-06-17-*`),
   - **ràng buộc không–thời gian**: nếu track cuối thấy ở `c'`, yêu cầu
     `t − t_last ∈ [t_min(c'→c), t_max(c'→c)]` lấy từ `topology.yaml`
     (cặp overlap thì `t_min = 0`).
3. **Ma trận chi phí** = `1 − cosine_similarity`, ô không khả thi đặt `inf`.
   Với cặp camera overlap, cộng thêm `λ · d_ground` — khoảng cách giữa hai điểm chân
   sau khi ánh xạ homography về mặt phẳng tham chiếu chung. `d_ground` so vị trí **tại
   cùng mốc thời gian** (trung vị trên các mốc chung của hai quỹ đạo, dung sai
   `ground_time_tol_ms`); không có mốc chung thì `ground_gap_policy` quyết định thả qua
   hay loại thẳng. Đo trên WildTrack 2026-09-04: so "điểm cuối ↔ điểm đầu" như thiết kế
   ban đầu làm kết quả TỆ ĐI, xem `docs/worklog/2026-09-04-5-*`.
4. **Hungarian** (`scipy.optimize.linear_sum_assignment`) trên ma trận đã mask,
   chạy **riêng cho từng camera**. Ghép một-một chỉ đúng trong phạm vi một camera; áp nó
   lên cả chiều liên camera thì một người xuất hiện ở N camera sẽ mất N−1 tracklet sang
   Global ID mới (đo được: recall 0.06 → 0.37 khi sửa).
5. Chấp nhận cặp gán nếu `cost < τ` (`configs/mct.yaml`); ngược lại **tạo Global ID mới**.
6. Cập nhật gallery của GlobalTrack (append có giới hạn kích thước + EMA), ghi SQLite.

**Hai chế độ, giữ cả hai:**
- `online` — chế độ thật, là sản phẩm bàn giao, dùng để đo độ trễ end-to-end.
- `offline` — chạy Hungarian theo lô trên toàn bộ tracklet đã hoàn tất. Không real-time.
  Vốn được coi là **cận trên** của độ chính xác, nhưng đo trên WildTrack 2026-09-04 cho
  kết quả NGƯỢC LẠI: online F1 0.929 vs offline 0.765. Lý do: ràng buộc hình học là hàm
  của thời gian, gán gần thời gian thực thì hai quỹ đạo mới trùng khoảng thời gian để so
  vị trí. Vẫn giữ cả hai chế độ để đối chiếu — chỉ đừng giả định chiều thắng thua trước
  khi đo (`eval/compare_online_offline.py`).

Mọi ngưỡng nằm trong `configs/mct.yaml`, **không hardcode trong code** — cần sweep tham số ở tuần 16–17.

> Đặc tả trên là thiết kế tại thời điểm viết tài liệu này. Nếu lệch với `src/mct/associator.py`
> hoặc `configs/mct.yaml` đang chạy thực tế, **code và config luôn đúng hơn tài liệu** — coi
> phần này là ngữ cảnh lịch sử để hiểu ý đồ ban đầu, không phải đặc tả sống. Cập nhật lại đoạn
> này nếu phát hiện lệch đáng kể.

## 7. Đánh giá

- **Single-camera** (MOTA/MOTP/IDF1/HOTA): xuất theo định dạng MOT Challenge, chạy TrackEval.
- **Cross-camera**: ghép các camera thành một chuỗi ảo (offset `frame_id` theo camera),
  dùng `global_id` làm ID, rồi chạy nhóm chỉ số Identity/HOTA — cách làm quen thuộc của AI City Challenge.
- **Hiệu năng**: FPS/luồng, độ trễ end-to-end, GPU/VRAM. Mục tiêu đề cương: 3–4 luồng, ≥15 FPS/luồng, <1s.
  - **Định nghĩa "<1 s"** (chốt phiên 32, `docs/worklog/2026-10-02-32-*`): p95 của HAI đại lượng
    phải < 1 s. Cả hai tính từ lúc khung tới DeepStream (`t0`) đến lúc kết quả lên `mct:global`.
    (1) **Độ trễ theo khung**: mọi khung của người đã có Global ID.
    (2) **Thời gian tới Global ID**: từ khung đầu tiên của tracklet đến lần phát đầu tiên.
    Chấm bằng `tools.latency_report`. Đừng dùng cột end-to-end của bảng đoạn: cột đó chỉ đo khung
    mới nhất của mỗi lần phát. Camera, mạng, jitter buffer (trước `t0`) và trình duyệt (sau `t4`)
    không nằm trong định nghĩa; đo riêng ở M6.
  - Vế (1) đạt nhờ **đường phát vị trí** (`publish.position_interval_ms`, mặc định 100): người đã
    có Global ID được phát ngay khi có khung, không chờ cửa sổ. Nhờ vậy p95 giảm từ 1.05 s xuống
    khoảng 0.19 s, mà kết quả liên kết không đổi. Vế (2) chỉ phụ thuộc `window_ms`: p95 khoảng
    1.11 s ở 1000 ms, khoảng 0.94 s ở 500 ms. **Mặc định là 500 từ 2026-10-03** (người dùng duyệt;
    WildTrack n = 3 không mất độ chính xác). Còn phải đo ở M6: độ chính xác ở 25 fps và (B) bằng
    đồng hồ thật.
- Ground-truth tự gán bằng CVAT → `tools/cvat_to_mot.py` → `eval/gt/`.
- **Dữ liệu tự thu (M6)**: quy trình đầy đủ ở `docs/m6/README.md`, chấm bằng `eval.run_lab_eval`
  (n lần chạy pipeline × biến thể cấu hình). Ngoài HOTA/IDF1 còn báo **độ chính xác bàn giao
  danh tính theo loại cặp** (`eval.eval_handover`: chồng lấn / không chồng lấn / quay lại cùng
  camera). Đây là con số trực tiếp cho đóng góp chính, vì HOTA gộp mọi camera nên không cho biết
  phần nào tốt, phần nào kém. Chú thích nhảy khung (5 fps trên video 25 fps) thì mọi bước chấm
  phải `--only-gt-frames`; `run_lab_eval` tự bật cờ này.

**Số đo trên fixture WildTrack cũ (`wildtrack_to_fixture.py`) là CẬN TRÊN, không phải hiệu
năng hệ thống.** Fixture đó dùng bbox ground-truth và `local_track_id` sinh từ `personID` —
tức tracking đơn camera lý tưởng: tracklet dài, không id-switch, không bỏ sót. Đo 2026-09-04
trên cùng dataset, cùng cấu hình, cùng code chấm điểm: F1 **0.752** trên fixture đó so với
**0.170** trên fixture do pipeline DeepStream thật sinh ra. Mọi con số của `src/mct` lấy từ
fixture cũ phải ghi kèm chữ "cận trên (SCT lý tưởng)" khi vào chương 6.

**WildTrack có hai giao thức chấm, cho ra số khác nhau cỡ gấp đôi.** Luôn ghi rõ số lấy theo
giao thức nào:
- **Hộp ảnh** (`eval.compare_oracle_tracker`, qua `tools/export_trackeval.py`): IoU 0.5 trên chuỗi
  ảo ghép 7 camera, tính TOÀN KHUNG. Dùng để tách lỗi theo từng tầng detector / tracker / liên kết
  (phiên 24). Giao thức này **đánh giá thấp detector**: WildTrack chỉ chú thích người trong lưới
  12 × 36 m, nên người thật đứng ngoài lưới bị tính là FP. Ở 640 có 60% FP nằm ngoài vùng;
  precision toàn khung là 0.557, còn nếu chỉ tính trong vùng là 0.760 (`eval/diagnose_fp_region.py`,
  phiên 25).
- **Điểm mặt đất** (`eval/eval_ground_plane.py`): chân hộp → homography → trung vị qua các camera,
  mỗi `(khung, Global ID)` cho một điểm, khớp trong T mét, chỉ tính trong lưới chú thích. Đây là
  giao thức của các bài WildTrack (MVDet, EarlyBird, TrackTacular…), dùng khi cần đặt cạnh tài liệu.
  Tuy vậy vẫn **không so thẳng được** với các bài đó: họ gộp view ngay trong mạng và học trên
  chính WildTrack, còn đồ án thì không học gì trên WildTrack.

Cùng một pipeline thật (YOLO11s 640, n = 3): HOTA hộp ảnh 15.7, HOTA mặt đất trong vùng 31.1
(T = 1 m, không NMS), hoặc 32.1 nếu bật NMS 0.5 m (phiên 26). Mọi số WildTrack phải ghi kèm:
giao thức, toàn khung hay trong vùng, ngưỡng (IoU hoặc T mét), NMS, và tập khung (400 khung hay
40 khung test).

**Baseline có sẵn: MV3DT** (NVIDIA, trong DeepStream từ 8.0; bài arXiv 2606.13127). Hệ này
zero-shot, không học trên WildTrack, và báo IDF1 96.5 / MOTA 93.1 ở 27 FPS trên WildTrack. Nó chỉ
chạy được với **camera chồng lấn**, và cần DeepStream 8–9 (Ubuntu 24.04, driver ≥ 580). Vai trò
trong đồ án là **mốc so sánh cho phần camera chồng lấn**, không phải sản phẩm. Đóng góp chính của
đồ án là liên kết cho cấu hình hỗn hợp chồng lấn/không chồng lấn, chạy thời gian thực (định vị
chờ GVHD chốt, phiên 29). **Giao thức chấm của MV3DT đã đọc ở phiên 30** (`docs/worklog/2026-09-28-30-*`).
- Tập test là 10% khung cuối (40 khung).
- Bài KHÔNG nêu ngưỡng khoảng cách, vùng, công cụ chấm, và phần cứng của 27 FPS.
- Chính bài có hai bộ số: 96.5 / 93.1 ở bảng, 94.3 / 93.3 ở lời văn.

Chỉ đặt số của nó cạnh biến thể "điểm mặt đất, 40 khung test, T = 1 m, trong vùng" của đồ án,
và ghi rõ T = 1 m là suy luận từ EarlyBird/TrackTacular cùng bảng.

Khi báo cáo số: luôn ghi kèm cấu hình GPU, model, độ phân giải, số luồng. Số không tái lập được thì vô nghĩa.

## 8. Quy ước code

- Định danh, docstring, comment: **tiếng Anh**. Tài liệu trong `docs/` và `README.md`: **tiếng Việt**.
- Type hints toàn bộ; dataclass cho mọi cấu trúc dữ liệu qua ranh giới module.
- Format/lint: `ruff format` + `ruff check`. Test: `pytest`.
- Config đọc từ YAML trong `configs/`, secret/đường dẫn máy từ `.env` (mẫu: `.env.example`).
  Không hardcode đường dẫn tuyệt đối, IP camera, hay ngưỡng thuật toán.
- Log dùng `src/common/logging.py` (structured), không dùng `print` trong code chạy production.
- Test nào cần GPU/DeepStream: đánh dấu `@pytest.mark.gpu` để bộ test ngoài máy GPU skip được.

## 9. Lộ trình (bám theo chương 5 đề cương, 18–20 tuần)

| Mốc | Tuần | Nội dung | Máy |
|---|---|---|---|
| M0 | 1–2 | Khung repo, `schema.py`, wrapper Redis, `replay_metadata.py`, fixture tổng hợp, dashboard rỗng | máy dev |
| M1 | 3–4 | Pipeline DeepStream 1 camera: file/RTSP → YOLO (weight gốc, chưa fine-tune) → nvtracker → probe in ra console | `vast-gpu` |
| M2 | 5–7 | Detector: YOLO11s **pretrained COCO, không fine-tune** + lọc lớp person tại nvinfer → ONNX; trên `vast-gpu`: TensorRT engine, đo FPS, `nvstreammux` 3–4 luồng | `vast-gpu` |
| M3 | 8–10 | Re-ID: OSNet **pretrained, không fine-tune** (ưu tiên checkpoint đa nguồn/khái quát hoá miền); trên `vast-gpu`: tích hợp vào pipeline, publish Redis, **ghi fixture thật** | `vast-gpu` |
| M4 | 11–13 | **Module liên kết đa camera** (đóng góp chính) — phát triển bằng fixture M3 | máy dev |
| M5 | 14–15 | SQLite store + dashboard realtime | máy dev |
| M6 | 16–17 | Dataset tự thu + CVAT + TrackEval + sweep tham số; **chỉ ở đây mới cân nhắc fine-tune**, và làm dưới dạng ablation có/không fine-tune trên chính dữ liệu lab | cả ba |
| M7 | 18–20 | (tuỳ chọn) Jetson + viết báo cáo | — |

**Vì sao M2/M3 không còn bước fine-tune** (chốt 2026-09-04, xem
`docs/worklog/2026-09-04-7-m2-detector-pretrained.md`): weight pretrained của cả hai model
đã được huấn luyện trên **chính** những bộ mà lộ trình cũ định fine-tune lại — YOLO11s trên
COCO (lớp `person` nằm sẵn trong đó), OSNet của torchreid trên Market-1501/MSMT17. Fine-tune
trên tập con của dữ liệu model đã thấy không tạo được uplift đáng kể, chỉ tốn GPU-hour và
~50G đĩa cụm. Fine-tune chỉ có nghĩa khi có **domain gap đo được**, và đồ án đã có bằng chứng
định lượng cho hướng đó: trên WildTrack, checkpoint domain-generalization vượt checkpoint
Market-1501 chuyên biệt **+25% F1** (0.346 vs 0.277, phiên 4) — tức khái quát hoá miền ăn
đứt chuyên biệt hoá trong miền. Nên: dùng pretrained, đo trên dữ liệu tự thu ở M6, và **nếu**
thấy tụt rõ thì mới fine-tune trên chính dữ liệu lab — trình bày như một *ablation* (có/không
fine-tune), không phải một bước bắt buộc của pipeline chính.

**Mở lại lựa chọn detector (2026-09-28, phiên 29).** Quyết định trên chỉ trả lời "có fine-tune
không". YOLO11s COCO chưa từng được so với một detector chuyên cho người, trong khi phiên
21/24/26 cho thấy đầu vào là tầng mất điểm lớn nhất. Cụ thể, thay hộp GT + id GT vào pipeline mà
giữ nguyên engine thì HOTA mặt đất tăng 31.1 → 63.8.
- **Ứng viên số 1:** PeopleNet Transformer (NVIDIA, chạy trong `nvinfer`; cũng là detector
  MV3DT dùng).
- **Dự phòng:** RF-DETR, YOLO26.
- **Vẫn giữ quy tắc** pretrained và không fine-tune trên WildTrack.
- **Tiêu chí:** n = 3, chấm cả hai giao thức ở mục 7, kèm FPS 4 luồng.
- **Kết quả phiên 30: PeopleNet Transformer KHÔNG thắng, vẫn giữ YOLO11s 640.** Đo trên WildTrack,
  n = 3, cả hai giao thức:
  - hộp ảnh: v1.1 13.87 ± 0.33 so với YOLO 15.79 ± 0.47;
  - mặt đất trong vùng: v1.1 28.4 ± 1.1 so với YOLO 31.1 ± 0.8.
  - v2 kém hơn nữa và chỉ đạt 9 FPS/luồng (RTX A4000); v1.1 đạt 25 FPS/luồng, YOLO 106.
  - Lý do: PNT thấy nhiều người hơn, và 84% số hộp sai tăng thêm nằm NGOÀI lưới mà WildTrack chú
    thích. Các track ngoài vùng còn làm hỏng cả bước liên kết.
  - ROI mặt đất (phiên 31, lọc sau tracker) cũng không cứu được PNT. HOTA mặt đất: PNT
    28.4 → 28.0, YOLO 31.1 → 32.5 (sát nhiễu). Phần PNT kém trên mặt đất là do điểm trùng/ma
    sau khi gộp đa camera, không phải do hình học điểm chân. Chỗ nghẽn vẫn là liên kết.
- **YOLO26s (phiên 32): mới kiểm ở mức detector trên CPU, chưa chạy GPU.**
  - Trên COCO, YOLO26s chỉ hơn YOLO11s 1.6 mAP (0.8 nếu ở chế độ không NMS). Điểm mạnh của nó là
    tốc độ CPU/edge, không phải độ chính xác.
  - `eval/check_detector_cpu.py`, 280 ảnh WildTrack, ngưỡng 0.25: recall 0.552 so với 0.572 của
    YOLO11s; precision trong lưới 0.734 so với 0.741; ít hộp ngoài lưới hơn 19%.
  - Kết luận: không hơn ở mức detector, nên chưa đáng thuê GPU. Mọi thứ đã sẵn nếu cần chạy:
    `tools/export_yolo26.py` và `configs/pipeline/config_infer_yolo26_b{4,7}.txt`.

**Chuẩn bị M6 xong ở phiên 33** (`docs/worklog/2026-10-03-33-*`):
- toàn bộ công cụ cho dữ liệu tự thu, từ đồng bộ video điện thoại tới bảng điểm, đã diễn tập
  trọn chuỗi trên dữ liệu giả lập với TrackEval thật;
- thêm `association.max_cost_geometric` (ngưỡng riêng cho ô có bằng chứng vị trí; null = hành vi
  cũ, trùng từng dòng SQLite).
Phần còn lại của M6 là quay, chú thích, rồi chạy theo `docs/m6/README.md`.

**Thiết bị M6 chốt ở phiên 34 (2026-10-12): 3 camera IP Tiandy TC-C131N**, không dùng điện thoại.
cam01 và cam02 chồng lấn, cam03 không chồng lấn, nên mỗi buổi có đủ ba loại bàn giao. Ghi trên
một laptop bằng `tools.record_rtsp` (chỉ cần thư viện chuẩn + ffmpeg), độ lệch đo theo đồng hồ
laptop. Engine YOLO dùng batch 3 (`config_infer_yolo11_b3.txt`). Cách làm ở
`docs/m6/laptop-ghi-hinh.md`.

Bảng trên là **kế hoạch tham chiếu**, không phải tiến độ thật.

**Trạng thái hiện tại:** xem 2–3 file mới nhất trong `docs/worklog/` (quy ước ở mục 10) —
không lặp lại ở đây vì sẽ lỗi thời ngay khi tiến độ đổi.

## 10. Nhật ký làm việc — BẮT BUỘC

**Đầu mỗi phiên:** đọc 2–3 file mới nhất trong `docs/worklog/` để nạp lại ngữ cảnh —
đang ở mốc nào, thứ gì đang treo, giả định nào chưa xác minh.

**Cuối mỗi phiên:** ghi một file `docs/worklog/YYYY-MM-DD-<slug-khong-dau>.md`
theo `docs/worklog/_TEMPLATE.md`, rồi thêm một dòng vào bảng mục lục trong
`docs/worklog/README.md`. Quy ước đầy đủ nằm ở `docs/worklog/README.md`.

Hai mục quan trọng nhất, đừng bỏ trống nếu có nội dung:
- **Quyết định kỹ thuật** — chốt gì, **vì sao**, phương án nào bị loại. Trích thẳng vào
  chương 3/5 của báo cáo. Cuối kỳ ngồi nhớ lại lý do là không khả thi.
- **Số liệu đo được** — luôn kèm cấu hình (GPU, model, độ phân giải, số luồng). Cho chương 6.

Quyết định kiến trúc lớn (đủ sức nặng để cần một trang riêng) thì tạo `docs/adr/NNN-<slug>.md`
và trong worklog chỉ link tới nó.

## 11. Cạm bẫy đã biết

- **Phiên bản DeepStream chưa chốt.** Định hướng: DeepStream 7.x trên Ubuntu 22.04 (CUDA 12.x, TensorRT 10.x).
  Chốt phiên bản chính xác vào `.env` + `docker/deepstream.Dockerfile` **sau khi kiểm tra driver
  trên máy GPU thật** — DeepStream rất kén cặp driver/CUDA/TensorRT. Dùng Docker image chính thức
  của NVIDIA ngay từ đầu, đừng cài native (đề cương chương 5.2 đã liệt kê đây là rủi ro số 1).
  Repo đang chạy **DeepStream 7.1**. Nếu muốn chạy baseline MV3DT thì phải dùng một image
  DeepStream 8–9 riêng (Ubuntu 24.04, driver ≥ 580, cần kiểm khi thuê máy). Không nâng pipeline
  chính chỉ vì baseline.
- **Đường lấy Re-ID embedding: đã chốt (A)** — ReID extractor tích hợp trong `nvtracker`
  (NvDCF), bật bằng khối `ReID:` trong config tracker; embedding ra qua user meta. Đường (B)
  — SGIE `nvinfer` thứ hai (`process-mode=2`, `output-tensor-meta=1`) chạy OSNet trên crop,
  đúng như đề cương mục 3.3 — giữ lại làm dự phòng, code vẫn đọc được cả hai.
  Mọi chi tiết phụ thuộc phiên bản gom trong `src/ds_pipeline/reid_meta.py`; API dùng ở đó
  tra từ binding `pyds` v1.2.0 (bản của DeepStream 7.1), **không đoán từ bản khác**.
- **`outputReidTensor: 1` là bắt buộc nếu muốn đọc embedding từ probe.** Thiếu nó, tracker
  vẫn trích đặc trưng và vẫn dùng nội bộ để tái liên kết, nhưng KHÔNG gắn vào user meta —
  probe đọc ra `None`, `src/mct` không có gì để so, và pipeline chạy "thành công" mà không
  sinh ra dữ liệu nào có ích. Lại một lỗi không triệu chứng.
- **NvMultiObjectTracker bỏ qua IM LẶNG khoá lạ hoặc khoá đặt sai khối** trong file config
  tracker. Vì vậy "không thấy cảnh báo trong log" KHÔNG chứng minh tham số có tác dụng —
  phải kiểm bằng thí nghiệm bác bỏ được: đổi giá trị sang mức cực đoan và xem hành vi có
  đổi không. Đã dùng cách này xác minh `reidExtractionInterval` (2026-09-04).
- **`nvinfer` và `nvtracker` phân giải đường dẫn tương đối KHÁC NHAU.** `nvinfer` lấy gốc
  là thư mục chứa file config (nên `config_infer_yolo11.txt` dùng `../../models/...`);
  low-level lib của `nvtracker` lấy gốc là **thư mục làm việc** của tiến trình. Để nhầm
  kiểu của bên kia thì nvtracker báo `!![ERROR] ONNX file does not exist` và cả pipeline
  chết (đo 2026-09-04).
- **Cấu hình phải là LF, không CRLF** (`.gitattributes` đã ghim `configs/**`). File CRLF
  vẫn parse được nên không có triệu chứng, nhưng mọi `sed 's/x$/y/'` sẽ im lặng không khớp
  — suýt dẫn tới kết luận sai rằng một tham số tracker không có tác dụng.
- **`model-engine-file` của DeepStream-Yolo bị bỏ qua khi GHI, nhưng tôn trọng khi ĐỌC.**
  Engine build xong nằm ở `<cwd>/model_b<N>_gpu0_fp16.engine`, không phải chỗ config khai.
  Không chép sang đúng tên thì mỗi lần chạy lại build lại ~3 phút (xác nhận lần 2 vào
  2026-09-04, lần đầu ở worklog 2026-09-03).
- **Toạ độ bbox theo streammux, không phải theo camera** — xem mục 5.
- **PeopleNet Transformer có ba bẫy không triệu chứng** (phiên 30). Cả ba đều có test ở
  `tests/test_pipeline_configs.py`:
  - người là **lớp 1** (labels `BG, Person, Face, Bag`), nên phải đặt `pgie.person_class_id: 1`
    trong streams YAML, nếu không probe bỏ sạch hộp;
  - chuẩn hoá là **ImageNet**, dù thẻ NGC ghi 1/255 (sai thì recall v1 22/33 → 2/33);
  - `topk=20` của config mẫu NVIDIA cắt mất người ở khung đông, kể cả khi `cluster-mode=4`.
  Kiểm ONNX trên CPU trước khi thuê máy: `python -m tools.check_peoplenet_cpu`.
- **Đồng bộ thời gian giữa các camera là điều kiện sống còn** cho ràng buộc thời gian di chuyển.
  Bật NTP trên mọi nguồn; điện thoại Android phát RTSP thường lệch — đo và ghi lại offset.
  Điện thoại tự quay ra FILE thì đồng bộ bằng tiếng vỗ tay (`tools.sync_recordings`). Công cụ đó
  cũng chuyển VFR → fps cố định; không chuyển thì "khung thứ i" của pipeline và của CVAT lệch nhau.
  Camera IP ghi trên cùng một laptop (`tools.record_rtsp`) thì độ lệch đo theo đồng hồ laptop.
  Ở hiện trường không có Internet nên camera không có NTP, vì thế **đừng dùng giờ in trên hình
  để đồng bộ**.
- **Công cụ in tiếng Việt ra stdout chết trên Windows khi chuyển hướng đầu ra** (cp1252,
  `UnicodeEncodeError` sau khi đã tính xong). Mọi `main()` có `print` phải gọi
  `sys.stdout.reconfigure(encoding="utf-8")`. Đã dính ở `compare_oracle_tracker` và
  `estimate_transit` (phiên 33).
- **Điện thoại Android phát RTSP** (đề cương mục 4.1.2) có latency và jitter cao hơn camera IP.
  Đừng dùng nó cho cặp camera overlap cần homography chính xác.
- **VRAM**: chạy đồng thời YOLO + Re-ID trên 4 luồng dễ chạm trần trên GPU 8GB.
  Giảm `batch-size` của SGIE trước, rồi mới giảm độ phân giải suy luận.
- **Quyền riêng tư** (đề cương mục 4.3.3): dữ liệu người thật chỉ dùng cho học thuật, có đồng thuận,
  không commit vào git (`data/` đã ignore).
  - **Làm mờ mặt** trước khi đưa vào báo cáo viết, git, hoặc bất cứ thứ gì công bố ra ngoài.
  - **Ngoại lệ (GVHD + người dùng chốt 2026-12-07):** slide và video chỉ để chiếu nội bộ trong buổi
    bảo vệ thì được KHÔNG làm mờ. Ở đây không có mục đích thương mại, và người tham gia đã ký đồng thuận.
  - Luôn giữ song song bản có làm mờ: `render_video.py`/`render_engine.py` không làm mờ chỉ khi
    truyền `--no-blur`; `build_deck.py` dựng bản làm mờ khi đặt `BLUR=1`. Bản không làm mờ không
    bao giờ được đăng hay chia sẻ ra ngoài.
  - **Ngoại lệ thứ hai (người dùng chốt 2026-12-08):** riêng video dọc `data/lab/vidgen/s2_1/mtmct_noblur.mp4`
    (s2_1, giây 31–60) được đăng TikTok/Reels không làm mờ. Người dùng xác nhận mọi người trong hình đã đồng ý
    công khai. Không áp dụng cho buổi hay video khác.
- *(Các mục `ut-hpc` dưới đây là LỊCH SỬ — tài khoản cụm bị khoá từ 2026-09-10. Giữ lại vì
  chúng giải thích các quyết định đã ghi trong worklog phiên 1–21.)*
- **`ut-hpc`: node tính toán KHÔNG có Internet, head node CÓ.** Đã đo 2026-09-03: từ `ctit091`,
  `curl` tới pypi/github/docker registry đều không phản hồi; từ `hpc-head1` đều 200. Mọi thứ
  chạm mạng (pip, tải dataset, weight tự tải của Ultralytics, `singularity pull`) phải làm trên
  head node trước; job chỉ đọc từ đĩa. Đây là cạm bẫy số 1 — job có lệnh gọi mạng sẽ treo tới
  hết `--time` rồi chết.
- **`ut-hpc` không có Docker.** `docker/deepstream.Dockerfile` không dùng được ở đây (mà cũng
  không cần — `ut-hpc` không chạy DeepStream). Không cần container để fine-tune: conda env đặt
  trong `$HOME` (NFS) chạy được CUDA trên node tính toán, đã xác minh bằng job thật. Giữ
  `module load singularity/3.9.5` làm phương án dự phòng.
- **`ut-hpc` là cụm dùng chung — không chạy gì nặng trên head node (`hpc-head1`).** Mọi việc cần
  GPU phải qua `sbatch --partition=main-gpu --gres=gpu:...`. Dùng `main-gpu` (26 node,
  `AllowAccounts=ALL`), **không** dùng `students` (đúng 1 node `hpc-node08`, hay pending):
  đo 2026-09-03, `main-gpu` chờ ~40s trong khi `students` pending vô hạn định.
  `srun` foreground dễ bị treo chờ hàng đợi khi node đang bận —
  ưu tiên `sbatch` (job không đồng bộ) cho việc chạy lâu, dùng `squeue -u $USER` để theo dõi thay
  vì đoán thời gian chờ.
- **Máy vast.ai còn hỏng theo hai kiểu nữa** (phiên 30, 2 trong 3 máy thuê):
  - **GPU bị hạ xung vì nhiệt.** Ví dụ: T4 offer `13790355`, 84 °C, SM chỉ còn 300/1590 MHz,
    `SW Thermal Slowdown: Active`. Không có lỗi nào, chỉ chậm đi khoảng 5 lần. Khi đó pipeline không
    theo kịp WildTrack 14 ảnh/s, `ts_ms` giãn ra, và fixture không còn so được. Kiểm bằng
    `nvidia-smi --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active` **trong lúc
    GPU đang tải**. `docker/vast_pnt.sh` ghi sẵn các cột này.
  - **Thiếu hẳn `libnvcuvid.so`** dù `NVIDIA_DRIVER_CAPABILITIES=all` (T4 offer `13080903`, driver
    580). Bước kiểm NVDEC bên dưới bắt được ngay.
  - RTX A4000 offer `35674412` (Nhật, $0.088/h) chạy tốt, và đẩy dữ liệu từ VN sang nhanh. FPS đo trên
    máy này không so thẳng được với số T4 hay RTX 3090 cũ.
- **Instance vast.ai có thể hỏng NVDEC dù mọi thứ khác bình thường** (đo 2026-09-04: 2/3 máy
  thuê trong một phiên). `nvidia-smi`, CUDA, TensorRT, `libnvcuvid.so`, `/dev/nvidia*` đều
  đủ và đúng, nhưng `nvv4l2decoder` dừng ở `PREROLLING` vĩnh viễn, GPU 0%. Không kiểm được
  bằng cách xem thư viện — **phải chạy thử thật, và làm điều đó ĐẦU TIÊN** trên mọi instance
  mới, trước cả `vast_bootstrap.sh`:

  ```bash
  SAMPLE=/opt/nvidia/deepstream/deepstream/samples/streams/sample_720p.h264
  gst-launch-1.0 -e nvurisrcbin uri=file://$SAMPLE ! fakesink sync=false 2>&1 | grep -E "PREROLLED|PLAYING|EOS"
  ```

  Máy tốt in `PREROLLED → PLAYING → EOS`. Không tương quan với phiên bản driver; card
  datacenter (T4) chạy được, hai card tiêu dùng thì không. Bỏ qua bước 30 giây này đã tốn
  ~30 phút tiền thuê một lần rồi.
- **Image DeepStream 7.1 có `/usr/bin/ffmpeg` nhưng binary KHÔNG chạy** — thiếu
  `libFLAC.so.8`, `libmp3lame.so.0`, `libxvidcore.so.4` (image gỡ codec vì bản quyền).
  `command -v ffmpeg` vẫn thấy nên `apt install ffmpeg` bị bỏ qua. Sửa:
  `apt-get install -y libflac8 libmp3lame0 libxvidcore4` (tên gói chữ thường), rồi kiểm
  `ffmpeg -encoders` có `libx264` (đo 2026-09-10).
- **`FORCE_EXPORT_DEPS=1` (cài ultralytics) nâng numpy `1.26.4 → 2.x` trong image DeepStream, và
  `nvtracker` SEGFAULT (exit 139) ngay lúc build engine ReID** — im lặng: log chỉ dừng sau
  `Begin building engine for tracker ReID...`, còn `import pyds` vẫn OK nên bootstrap không bắt
  được. Chỉ đổi numpy về `pip install numpy==1.26.4` là pipeline chạy lại (đo 2026-09-20). Làm bước
  đó sau khi export ONNX xong. Ngoài ra `export_yolo11.py` đòi `yolo11s.pt` có sẵn ở cwd, không tự
  tải; đừng bọc nó trong `| tail` (che mất mã thoát).
- **Export YOLO26 hỏng theo hai cách nếu để phiên bản mặc định** (phiên 32). Dùng
  `python -m tools.export_yolo26` trong venv `mct-export` trên máy dev; không export trên `vast-gpu`.
  - ultralytics mới (8.4.171) làm `Detect.fuse()` bỏ nhánh một-một, export chết ở
    `KeyError: 'feats'`. Phải ghim `ultralytics==8.4.7`.
  - torch 2.14 mặc định exporter dynamo, và exporter này không trace được `.item()`. Phải dùng
    `dynamo=False`.
  Công cụ còn ghim commit và sha256 của script DeepStream-Yolo. Export lại cho ra file trùng từng byte.
- **CLI `vastai` trên máy dev** nằm ở `%APPDATA%\Python\Python313\Scripts\vastai.exe` (không trên
  PATH), khóa API ở `~/.config/vastai/vast_api_key`. `vastai destroy instance <id>` hỏi xác nhận và
  tự hủy bỏ khi không có stdin — phải thêm `-y`, rồi kiểm `vastai show instances` = 0. Lọc offer
  `inet_down >= 2500` trước khi xét giá (host chậm từng kẹt kéo image 11–28 phút).
- **Zip WildTrack của EPFL + Python đã vá CVE-2024-0450 = 971/2807 ảnh không giải nén
  được.** Bản vá thêm phép kiểm "Overlapped entries (possible zip bomb)", mà offset của zip
  này cuộn vòng qua mốc 4 GiB nên mọi entry sau mốc bị từ chối — cả `unzip` hệ thống.
  `tools/unzip_wildtrack.py` đã tắt phép kiểm đó cho từng entry (vẫn đòi đúng `file_size`).
  Trên `ut-hpc` hồi 2026-09-04 Python chưa có bản vá nên không lộ ra.
- **`pgrep -f`/`pkill -f` khớp luôn dòng lệnh của CHÍNH shell đang gọi nó** khi mẫu nằm trong
  chuỗi `ssh host '...'`. Vòng `while pgrep -f X` treo mãi; `pkill -f X` tự giết phiên ssh
  (đã dính cả hai, 2026-09-10). Dùng mẫu `[x]` (`pgrep -f "tools.unzip_wildtrac[k]"`) và gửi
  script qua `ssh host 'bash -s' <<'EOF'` để dòng lệnh phía xa chỉ là `bash -s`.
- **`cmd | grep -q X` dưới `set -o pipefail` báo lỗi GIẢ**: `grep -q` thoát ngay khi khớp,
  `cmd` nhận SIGPIPE, pipeline trả mã khác 0. Dùng `grep -c X >/dev/null`.
- **Đừng kill pipeline trong lúc build engine TensorRT.** Build batch 7 mất ~5 phút và GPU
  util có lúc về 0% — im lặng KHÔNG có nghĩa là treo. Kiểm bằng `ls` xem file `.engine` có
  đang lớn dần không, đừng đoán.
- **`vast-gpu` thuê theo phiên** — không giả định nó đang tồn tại. `~/.ssh/config` phải cập nhật
  `HostName`/`Port` mỗi lần thuê instance mới. Kiểm tra Docker và phiên bản driver ngay khi thuê,
  đừng giả định giống lần trước.
- **Home trên `ut-hpc` còn ~113G/1TB (2026-09-03).** Kiểm tra `df -h $HOME` trước mỗi lần tải
  dataset. Từ 2026-09-04 áp lực này giảm hẳn: bỏ fine-tune trên COCO/MSMT17 nghĩa là không
  cần ~50G dataset benchmark trên cụm nữa.
- **Trọng số model không đi qua git.** Fine-tune xong trên `ut-hpc`, chép `.onnx`/`.pt` sang
  `models/` (gitignored) rồi rsync/scp sang `vast-gpu` khi cần chạy pipeline.

## 12. Lệnh (tên chuẩn hoá cho Makefile — tham chiếu, không phải cam kết đã cài đặt đủ)

```bash
# Trên máy dev — không cần GPU
make dev                # cài deps CPU (pip install -e ".[dev]")
make test               # pytest, bỏ qua test có mark gpu
make lint               # ruff check + ruff format --check
make up                 # docker compose: redis + mct-engine + dashboard
make replay FIXTURE=tests/fixtures/two_cam_walk.jsonl   # phát lại metadata vào Redis
make eval               # chạy TrackEval trên kết quả trong eval/
make engine-latency     # engine + đo mốc t0..t4 ra data/latency.jsonl
make latency-report     # trung vị/p90/p99 TỪNG ĐOẠN — tìm khâu gây đuôi trễ

# Dữ liệu tự thu (M6) — docs/m6/README.md; máy dev Windows không có make, lệnh Python ở đó
python src/tools/record_rtsp.py check                  # trên laptop ghi hình: camera, ffmpeg, đĩa
python src/tools/record_rtsp.py record --session s1    # ghi 3 camera -> data/lab/raw/s1/ + record.json
make lab-homography     # điểm sàn configs/lab/ground_points.yaml -> configs/lab/homography/
make lab-gt LAB_SESSION=s1       # CVAT data/cvat/s1/*.xml -> eval/gt/lab_s1 + fixture GT
make lab-transit LAB_SESSION=calib   # transit time từ đoạn hiệu chỉnh -> đề xuất topology
make lab-check LAB_SESSION=s1    # kiểm cấu hình TRƯỚC khi thuê GPU (phải 0 FAIL)
make lab-eval LAB_SESSION=s1     # 3 lần chạy pipeline -> data/lab/eval/s1/summary.md

# ⚠️ Trên máy GPU (vast-gpu) — xác nhận với người dùng trước khi chạy, tính phí theo giờ (mục 2)
make ds-build           # build docker/deepstream.Dockerfile
make ds-run             # chạy pipeline theo configs/pipeline/streams.yaml
make ds-run-reid        # 4 luồng CÓ ReID (streams_reid.yaml) — đối chứng của streams_multi.yaml
make record OUT=tests/fixtures/<tên>.jsonl              # ghi Redis stream ra fixture
bash docker/vast_lab.sh run s1 3   # dữ liệu tự thu: 3 lần chạy + độ trễ đồng hồ thật (xem đầu file)
```
