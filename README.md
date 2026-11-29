# 🚀 Train Server YOLOv11 — RTX 5090

Hệ thống huấn luyện mô hình **YOLOv11** trên **NVIDIA GeForce RTX 5090 (32GB VRAM)**.

---

## ⚡ NHANH: 3 Lệnh Trực Tiếp (Không Cần File Trung Gian)

### 📂 Lệnh 0 — Kéo code về server

```powershell
git clone https://github.com/Vqd2k6/train-yolo11-mitech.git Train_Server
cd Train_Server
# Lần sau cập nhật code mới:  git pull
```

> Mở **PowerShell** tại thư mục `Train_Server`, chạy lần lượt:

---

### 📥 Lệnh 1 — Tải & Cài Python 3.12 Trực Tiếp

```powershell
Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe" -OutFile "$env:TEMP\py312.exe" -UseBasicParsing; Start-Process "$env:TEMP\py312.exe" -ArgumentList '/quiet InstallAllUsers=1 PrependPath=1 Include_pip=1 Include_launcher=0 TargetDir="C:\Program Files\Python312"' -Wait; Remove-Item "$env:TEMP\py312.exe" -Force
```

> ⏱ Mất ~1 phút. Cần **quyền Admin** (chuột phải PowerShell → Run as Administrator).

---

### 📦 Lệnh 2 — Cài PyTorch CUDA 12.8 (stable) rồi tới thư viện

> **Thứ tự quan trọng:** cài torch từ index `cu128` TRƯỚC. Nếu cài `ultralytics` trước, pip sẽ kéo torch bản CPU từ PyPI.

```powershell
$py = "C:\Program Files\Python312\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"
```

> Dòng cuối phải in `True` và có `sm_120` trong danh sách. Không cần `torchaudio`.
> ⏱ Mất **5–15 phút** (tải ~3GB).

---

### 🚀 Lệnh 3 — Chạy Train (bộ dataset unified, YOLO11l @ 960)

Copy `yolo_dataset_unified.zip` vào `Train_Server\datasets\` rồi chạy:

```powershell
& "C:\Program Files\Python312\python.exe" train_unified.py
# Tuỳ chỉnh:   ... train_unified.py --batch 16 --epochs 300 --cache disk
# Resume:      ... train_unified.py --resume
```

> Lần đầu chạy, Ultralytics cần **Internet** để tải `yolo11l.pt`, `yolo11n.pt` (AMP check) và font `Arial.ttf`.
> Server offline thì copy sẵn `yolo11l.pt` vào `Train_Server\` và chạy với `--model yolo11l.pt`.

---

## 🖥️ Cấu Hình Phần Cứng & Môi Trường

| Thông số | Chi tiết |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 5090 — 32 GB VRAM — Blackwell `sm_120` |
| **Python** | `3.12` tại `C:\Program Files\Python312\python.exe` |
| **PyTorch** | bản stable, build CUDA `cu128` trở lên (bắt buộc cho `sm_120`) |
| **YOLO** | Ultralytics `>= 8.3` (YOLO11) |

---

## 📁 Cấu Trúc Thư Mục

```text
Train_Server/
├── train_unified.py         # Script huấn luyện YOLO11l @ 960
├── requirements.txt
├── README.md
├── datasets/                # (không đưa lên git)
│   ├── yolo_dataset_unified.zip     # copy vào đây, tự giải nén lần đầu
│   └── yolo_dataset_unified/        # thư mục giải nén, data.yaml tự cập nhật path
└── runs/                    # (không đưa lên git) kết quả train
```

---

## ⚙️ Tham Số Dòng Lệnh

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--model` | `yolo11l.pt` | Weights khởi tạo |
| `--epochs` | `250` | Số epoch tối đa |
| `--imgsz` | `960` | Kích thước ảnh |
| `--batch` | `0.70` | Số nguyên (vd `16`) hoặc tỉ lệ VRAM cho AutoBatch |
| `--patience` | `40` | Early stopping |
| `--workers` | `8` | Luồng đọc ảnh |
| `--cache` | `none` | `ram` / `disk` để load ảnh nhanh hơn |
| `--device` | `0` | GPU id |
| `--run-name` | `yolo11l_unified_960` | Tên thư mục trong `runs/` |
| `--resume` | — | Train tiếp từ `runs/<run-name>/weights/last.pt` |

---

## 🔍 Khắc Phục Lỗi Thường Gặp

| Lỗi | Nguyên nhân | Khắc phục |
|---|---|---|
| `Không nhận được GPU NVIDIA CUDA` / `GPU_mem 0G` | Đang dùng torch bản CPU | Cài lại torch từ index `cu128` (Lệnh 2) |
| `không hỗ trợ sm_120` | Torch build CUDA cũ (< 12.8) | Cài lại torch từ index `cu128` |
| `No module named 'ultralytics'` | Chưa cài thư viện | `pip install -r requirements.txt` |
| `Không thấy cả thư mục ... lẫn file ...zip` | Thiếu dataset | Copy `yolo_dataset_unified.zip` vào `datasets/` |
| CUDA out of memory | Batch quá lớn | `--batch 0.6` hoặc `--batch 12` |

---

## 📊 Kết Quả Sau Train

| File | Mô tả |
|---|---|
| `runs/yolo11l_unified_960/weights/best.pt` | Model tốt nhất (mAP cao nhất) |
| `runs/yolo11l_unified_960/weights/last.pt` | Checkpoint cuối (dùng để resume) |
| `runs/yolo11l_unified_960/results.csv` | Lịch sử loss và mAP |
