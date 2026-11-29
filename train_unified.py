"""Train unified YOLO11l model on RTX 5090 (32GB) for maximum vehicle detection accuracy."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import zipfile
from pathlib import Path

import yaml

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
RUNS_DIR = BASE_DIR / "runs"
WEIGHTS_DIR = BASE_DIR / "weights"

DEFAULT_ZIP_NAME = "yolo_dataset_unified.zip"
DEFAULT_DATASET_NAME = "yolo_dataset_unified"
DEFAULT_RUN_NAME = "yolo11l_unified_960"


def parse_batch(value: str) -> int | float:
    """Accept an int batch (16, -1) or a float VRAM fraction (0.7)."""
    num = float(value)
    return int(num) if num.is_integer() else num


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments so defaults can be overridden without editing the file."""
    p = argparse.ArgumentParser(description="Train YOLO11l trên bộ yolo_dataset_unified (RTX 5090 32GB).")
    p.add_argument("--model", default="yolo11l.pt", help="Pretrained weights hoặc checkpoint (mặc định: yolo11l.pt)")
    p.add_argument("--dataset", default=DEFAULT_DATASET_NAME, help="Tên thư mục dataset trong Train_Server/datasets/")
    p.add_argument("--zip-name", default=DEFAULT_ZIP_NAME, help="Tên file zip nếu chưa giải nén")
    p.add_argument("--run-name", default=DEFAULT_RUN_NAME, help="Tên thư mục lưu run trong Train_Server/runs/")
    p.add_argument("--epochs", type=int, default=250, help="Số epoch tối đa (mặc định: 250)")
    p.add_argument("--imgsz", type=int, default=960, help="Kích thước ảnh train (mặc định: 960)")
    p.add_argument("--batch", type=parse_batch, default=0.78,
                   help="Batch: số nguyên (vd 16) hoặc tỉ lệ VRAM 0-1 cho AutoBatch (mặc định 0.78 = ~78%% VRAM; -1 = 60%%)")
    p.add_argument("--patience", type=int, default=40, help="Early stopping patience (mặc định: 40)")
    p.add_argument("--workers", type=int, default=12, help="Số luồng DataLoader CPU (mặc định: 12, tự giới hạn theo số nhân CPU)")
    p.add_argument("--cache", choices=["none", "ram", "disk"], default="none",
                   help="Cache ảnh để load nhanh hơn: ram (cần RAM lớn) | disk (ghi .npy cạnh ảnh) | none")
    p.add_argument("--device", default="0", help="GPU device id (mặc định: 0)")
    p.add_argument("--resume", action="store_true", help="Tiếp tục train từ runs/<run-name>/weights/last.pt")
    return p.parse_args()


def check_hardware(device: str, workers: int) -> None:
    """Print GPU/CUDA info and fail early if this PyTorch build cannot run on the GPU (e.g. Blackwell sm_120)."""
    import torch

    print("=" * 60)
    print("KIỂM TRA PHẦN CỨNG")
    print(f"Python  : {sys.version.split()[0]}")
    cpus = os.cpu_count() or 1
    print(f"CPU     : {cpus} luồng | workers yêu cầu: {workers}")
    if workers > cpus:
        print(f"  [!] Máy chỉ có {cpus} luồng CPU -> Ultralytics sẽ tự hạ workers xuống {cpus}.")
    print(f"PyTorch : {torch.__version__}")
    print(f"CUDA    : {torch.version.cuda} | Available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("Không nhận được GPU NVIDIA CUDA! Có thể đang cài bản torch CPU — cài lại torch từ index cu128.")
    idx = int(device.split(",")[0]) if device.split(",")[0].isdigit() else 0
    props = torch.cuda.get_device_properties(idx)
    vram_gb = props.total_memory / (1024 ** 3)
    sm = f"sm_{props.major}{props.minor}"
    print(f"GPU {idx}   : {props.name} ({vram_gb:.1f} GB VRAM, {sm})")
    arch_list = torch.cuda.get_arch_list()
    if sm not in arch_list:
        raise RuntimeError(
            f"Bản PyTorch này không hỗ trợ {sm} (hỗ trợ: {arch_list}). "
            "RTX 50-series cần torch build CUDA >= 12.8 (index .../whl/cu128)."
        )
    try:
        import ultralytics
        print(f"Ultralytics: {ultralytics.__version__}")
    except ImportError as e:
        raise RuntimeError("Chưa cài ultralytics: pip install -r requirements.txt") from e
    print("=" * 60)


def resolve_model(name: str) -> str:
    """Prefer a local copy in weights/ (from download_weights.ps1); otherwise let Ultralytics download it."""
    p = Path(name)
    if p.exists():
        return str(p.resolve())
    local = WEIGHTS_DIR / p.name
    if local.exists():
        return str(local)
    print(f"Chưa có {local}, Ultralytics sẽ tự tải {p.name} (cần Internet). Chạy download_weights.ps1 để tải sẵn.")
    return name


def find_data_yaml(ds_dir: Path) -> Path:
    """Locate data.yaml at ds_dir or one level below (zip from Colab nests a folder) without scanning all images."""
    for cand in (ds_dir / "data.yaml", *sorted(ds_dir.glob("*/data.yaml"))):
        if cand.is_file() and "__MACOSX" not in cand.parts:
            return cand
    raise FileNotFoundError(f"Không tìm thấy data.yaml trong {ds_dir} hoặc thư mục con cấp 1")


def setup_dataset(dataset_name: str, zip_name: str) -> Path:
    """Unzip dataset if needed and rewrite data.yaml with absolute local paths."""
    ds_dir = DATASETS_DIR / dataset_name
    # Chấp nhận zip đặt trong datasets/ hoặc ngay thư mục gốc project (cạnh train_unified.py).
    zip_candidates = (DATASETS_DIR / zip_name, BASE_DIR / zip_name)
    zip_path = next((z for z in zip_candidates if z.is_file()), zip_candidates[0])

    # setup.ps1 tạo sẵn khung thư mục rỗng; chỉ coi là "đã có dataset" khi bên trong có file thật.
    has_files = ds_dir.exists() and any(p.is_file() for p in ds_dir.rglob("*"))
    if not has_files:
        if not zip_path.exists():
            raise FileNotFoundError(
                f"Dataset trống: chưa có ảnh trong {ds_dir} và không thấy file "
                f"{' hoặc '.join(str(z) for z in zip_candidates)}. "
                "Hãy copy yolo_dataset_unified.zip (hoặc ảnh/nhãn + data.yaml) vào Train_Server/datasets/."
            )
        if not zipfile.is_zipfile(zip_path):
            raise RuntimeError(f"{zip_path} không phải file zip hợp lệ (tải/copy chưa xong hoặc bị hỏng?).")
        # Giải nén vào thư mục tạm rồi đổi tên: nếu bị ngắt giữa chừng sẽ không để lại dataset dở dang.
        tmp_dir = ds_dir.with_name(ds_dir.name + ".partial")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print(f"Đang giải nén {zip_path} -> {ds_dir} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_dir)
        shutil.rmtree(ds_dir, ignore_errors=True)  # chỉ chứa thư mục rỗng (đã kiểm tra ở trên)
        tmp_dir.rename(ds_dir)

    yaml_path = find_data_yaml(ds_dir)
    ds_root = yaml_path.parent
    for split in ("train", "val"):
        if not (ds_root / split / "images").is_dir():
            raise FileNotFoundError(f"Thiếu thư mục {ds_root / split / 'images'}")

    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    data["path"] = str(ds_root.resolve())
    data["train"] = "train/images"
    data["val"] = "val/images"
    yaml_path.write_text(yaml.safe_dump(data, default_flow_style=False, allow_unicode=True, sort_keys=False), encoding="utf-8")
    n_train = sum(1 for _ in (ds_root / "train" / "images").iterdir())
    n_val = sum(1 for _ in (ds_root / "val" / "images").iterdir())
    print(f"Đã chuẩn hoá {yaml_path} (path={data['path']}, nc={data.get('nc')}, train={n_train}, val={n_val})")
    return yaml_path.resolve()


def main() -> None:
    args = parse_args()
    check_hardware(args.device, args.workers)

    from ultralytics import YOLO, settings

    # Cho Ultralytics tìm weights (vd yolo11n.pt dùng cho AMP check) trong weights/ của project.
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    if Path(settings["weights_dir"]).resolve() != WEIGHTS_DIR.resolve():
        settings.update({"weights_dir": str(WEIGHTS_DIR)})

    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    if args.resume:
        last_pt = RUNS_DIR / args.run_name / "weights" / "last.pt"
        if not last_pt.exists():
            raise FileNotFoundError(f"Không tìm thấy checkpoint để resume: {last_pt}")
        print(f"Đang resume từ: {last_pt}")
        YOLO(str(last_pt)).train(resume=True)
        return

    yaml_path = setup_dataset(args.dataset, args.zip_name)
    model_path = resolve_model(args.model)
    print(f"Khởi tạo model: {model_path} | imgsz={args.imgsz} | epochs={args.epochs} | batch={args.batch}")
    model = YOLO(model_path)
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=str(RUNS_DIR.resolve()),
        name=args.run_name,
        exist_ok=True,
        optimizer="auto",
        cos_lr=True,
        close_mosaic=15,
        amp=True,
        cache=False if args.cache == "none" else args.cache,
        # Augmentation tối ưu cho camera giao thông cố định (Sáng/Đêm)
        fliplr=0.5,
        flipud=0.0,
        degrees=0.0,
        perspective=0.0,
        mosaic=1.0,
        mixup=0.1,
        workers=args.workers,
        seed=42,
        plots=True,
    )
    print(f"Hoàn tất! Weights lưu tại: {RUNS_DIR / args.run_name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    # Guard này BẮT BUỘC trên Windows khi workers > 0 (DataLoader dùng spawn).
    main()
