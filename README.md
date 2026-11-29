# 🚀 Train Server YOLOv11 — RTX 5090

Hệ thống huấn luyện mô hình **YOLOv11** trên **NVIDIA GeForce RTX 5090 (32GB VRAM)**.

---

## ⚡ NHANH: Clone → bỏ data → 1 lệnh

```powershell
git clone https://github.com/Vqd2k6/train-yolo11-mitech.git Train_Server
cd Train_Server
# copy yolo_dataset_unified.zip vào Train_Server\  (hoặc Train_Server\datasets\)
.\train.bat
```

> **Máy chưa có git?** (hay gặp trên server thuê) — tải code dạng zip thay cho `git clone`:
> ```powershell
> [Net.ServicePointManager]::SecurityProtocol = 'Tls12'
> Invoke-WebRequest https://github.com/Vqd2k6/train-yolo11-mitech/archive/refs/heads/main.zip -OutFile Train_Server.zip -UseBasicParsing
> Expand-Archive Train_Server.zip -DestinationPath . -Force
> Rename-Item train-yolo11-mitech-main Train_Server
> cd Train_Server
> ```

`train.bat` sẽ:
- Lần đầu (chưa có `.venv\.setup_ok`): tự chạy `setup.ps1` cài Python 3.12 + `.venv` + PyTorch cu128 + thư viện + weights.
- Sau đó chạy `train_unified.py`: tự giải nén zip, chuẩn hoá `data.yaml`, kiểm tra GPU rồi train.
- Mọi tham số được chuyển tiếp: `.\train.bat --batch 16 --epochs 300`, `.\train.bat --resume`.

> Cập nhật code mới: `git pull`. Muốn cài lại môi trường: xoá `.venv\` hoặc chạy `setup.ps1 -Recreate`.
> Yêu cầu duy nhất trên máy: **NVIDIA driver ≥ 570** (RTX 50-series), có Internet ở lần chạy đầu, và `git`.

Phần dưới đây là chi tiết từng bước nếu muốn chạy tay.

---

### 📦 Lệnh 1 — Cài tự động (Python 3.12 + .venv + PyTorch cu128 + thư viện + tạo thư mục)

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

Script `setup.ps1` sẽ:
1. Tạo sẵn thư mục rỗng: `datasets\yolo_dataset_unified\{train,val}\{images,labels}`, `runs\`, `weights\`.
2. Kiểm tra `nvidia-smi` (NVIDIA driver).
3. Tìm Python 3.12; nếu chưa có thì tự tải và cài (có quyền Admin thì cài vào `C:\Program Files\Python312`, không thì cài cho user hiện tại).
4. Tạo virtual env `.venv\` riêng cho project.
5. Cài torch + torchvision từ index `cu128` **trước**, rồi mới cài `requirements.txt`.
6. Kiểm tra GPU có nhận và torch có hỗ trợ `sm_120` hay không.
7. Tải sẵn `yolo11l.pt` + `yolo11n.pt` vào `weights\` và font `Arial.ttf` (gọi `download_weights.ps1`).

| Tuỳ chọn | Tác dụng |
|---|---|
| `-SkipInstall` | Chỉ tạo thư mục, không cài gì |
| `-Recreate` | Xoá `.venv` cũ rồi cài lại từ đầu |
| `-SkipWeights` | Không tải weights |
| `-Cuda cu130` | Đổi bản CUDA của torch |

> Chạy lại nhiều lần vẫn an toàn: bước nào đã xong thì được bỏ qua. ⏱ Lần đầu mất khoảng **5–15 phút** (tải ~3GB).

---

### 📂 Lệnh 2 — Đặt dataset (chọn 1 cách)

- **Zip:** copy `yolo_dataset_unified.zip` vào thư mục gốc project hoặc `datasets\` → lần chạy train đầu tiên sẽ tự giải nén.
- **Thư mục:** copy ảnh/nhãn vào `datasets\yolo_dataset_unified\{train,val}\{images,labels}` và `data.yaml` vào `datasets\yolo_dataset_unified\`.

---

### 🚀 Lệnh 3 — Chạy Train (YOLO11l @ 960)

```powershell
.\.venv\Scripts\python.exe train_unified.py
# Tuỳ chỉnh:   .\.venv\Scripts\python.exe train_unified.py --batch 16 --epochs 300 --cache disk
# Resume:      .\.venv\Scripts\python.exe train_unified.py --resume
```

> `train_unified.py` tự dùng `weights\yolo11l.pt` nếu đã có; nếu chưa có thì Ultralytics sẽ tự tải (cần Internet).
> Tải riêng / tải thêm model khác:

```powershell
powershell -ExecutionPolicy Bypass -File .\download_weights.ps1                       # yolo11l + yolo11n + Arial.ttf
powershell -ExecutionPolicy Bypass -File .\download_weights.ps1 -Models yolo11l,yolo11x
.\.venv\Scripts\python.exe train_unified.py --model yolo11x.pt                        # tự lấy weights\yolo11x.pt
```

---

## 🖥️ Cấu Hình Phần Cứng & Môi Trường

| Thông số | Chi tiết |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 5090 — 32 GB VRAM — Blackwell `sm_120` |
| **Python** | `3.12`, chạy qua `.venv\Scripts\python.exe` |
| **PyTorch** | bản stable, build CUDA `cu128` trở lên (bắt buộc cho `sm_120`) |
| **YOLO** | Ultralytics `>= 8.3` (YOLO11) |

---

## 📁 Cấu Trúc Thư Mục

```text
Train_Server/
├── train.bat                # 1 lệnh: setup (lần đầu) + train
├── setup.ps1                # Cài môi trường + tạo thư mục
├── download_weights.ps1     # Tải sẵn yolo11*.pt vào weights\
├── train_unified.py         # Script huấn luyện YOLO11l @ 960
├── requirements.txt
├── README.md
├── datasets/                # (không đưa lên git)
│   ├── yolo_dataset_unified.zip     # copy vào đây, tự giải nén lần đầu
│   └── yolo_dataset_unified/        # thư mục giải nén, data.yaml tự cập nhật path
├── weights/                 # (không đưa lên git) file .pt tải sẵn
├── .venv/                   # (không đưa lên git) môi trường Python
└── runs/                    # (không đưa lên git) kết quả train
```

---

## ⚙️ Tham Số Dòng Lệnh

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--model` | `yolo11l.pt` | Weights khởi tạo |
| `--epochs` | `250` | Số epoch tối đa |
| `--imgsz` | `960` | Kích thước ảnh |
| `--batch` | `0.78` | Số nguyên (vd `16`) hoặc tỉ lệ VRAM cho AutoBatch (0.78 = ~78% VRAM) |
| `--patience` | `40` | Early stopping |
| `--workers` | `12` | Luồng đọc ảnh (tự giới hạn theo số nhân CPU) |
| `--cache` | `none` | `ram` / `disk` để load ảnh nhanh hơn |
| `--device` | `0` | GPU id |
| `--run-name` | `yolo11l_unified_960` | Tên thư mục trong `runs/` |
| `--resume` | — | Train tiếp từ `runs/<run-name>/weights/last.pt` |

---

## 🔍 Khắc Phục Lỗi Thường Gặp

| Lỗi | Nguyên nhân | Khắc phục |
|---|---|---|
| `Không nhận được GPU NVIDIA CUDA` / `GPU_mem 0G` | Đang dùng torch bản CPU | `.\setup.ps1 -Recreate` |
| `không hỗ trợ sm_120` | Torch build CUDA cũ (< 12.8) | `.\setup.ps1 -Recreate` |
| `No module named 'ultralytics'` | Chưa cài thư viện | Chạy lại `.\setup.ps1` |
| `Dataset trống: ... không thấy file ...zip` | Thiếu dataset | Copy `yolo_dataset_unified.zip` vào thư mục gốc hoặc `datasets/` |
| `không phải file zip hợp lệ` | Zip tải/copy chưa xong hoặc hỏng | Tải lại zip, xoá thư mục `datasets/yolo_dataset_unified` rồi chạy lại |
| `running scripts is disabled` | Windows chặn chạy file .ps1 | Chạy kèm `-ExecutionPolicy Bypass` như Lệnh 1 |
| CUDA out of memory | Batch quá lớn | `--batch 0.6` hoặc `--batch 12` |

---

## 📊 Kết Quả Sau Train

| File | Mô tả |
|---|---|
| `runs/yolo11l_unified_960/weights/best.pt` | Model tốt nhất (mAP cao nhất) |
| `runs/yolo11l_unified_960/weights/last.pt` | Checkpoint cuối (dùng để resume) |
| `runs/yolo11l_unified_960/results.csv` | Lịch sử loss và mAP |
