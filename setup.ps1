<#
.SYNOPSIS
  Cài môi trường train YOLO11 trên Windows server (RTX 5090) và tạo sẵn thư mục dataset.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\setup.ps1
  powershell -ExecutionPolicy Bypass -File .\setup.ps1 -SkipInstall      # chỉ tạo thư mục
  powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Cuda cu130        # đổi bản CUDA của torch
#>
param(
    [string]$PythonVersion = "3.12.10",
    [string]$Cuda = "cu128",
    [switch]$SkipInstall,
    [switch]$Recreate,         # xoá .venv cũ và cài lại từ đầu
    [switch]$SkipWeights       # không tải sẵn yolo11l.pt / yolo11n.pt
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # Invoke-WebRequest nhanh hơn nhiều khi tắt thanh tiến trình
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$Root = $PSScriptRoot
$Venv = Join-Path $Root ".venv"
$VenvPy = Join-Path $Venv "Scripts\python.exe"
$Major, $Minor = $PythonVersion.Split(".")[0..1]
$Tag = "$Major$Minor"   # "312"

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Ok($msg)   { Write-Host "    [OK] $msg" -ForegroundColor Green }
function Warn($msg) { Write-Host "    [!]  $msg" -ForegroundColor Yellow }

# Run/Probe cố ý KHÔNG khai báo param(): dùng $args để PowerShell không bắt nhầm cờ của lệnh ngoài
# (vd "-r" của pip sẽ bị hiểu thành tham số "-Rest" nếu hàm có param tên Rest).
function Run {
    # Chạy lệnh ngoài và dừng ngay nếu exit code != 0 (PowerShell không tự làm việc này).
    $exe = $args[0]; $rest = @($args | Select-Object -Skip 1)
    & $exe @rest
    if ($LASTEXITCODE -ne 0) { throw "Lệnh thất bại (exit $LASTEXITCODE): $exe $($rest -join ' ')" }
}

function Probe {
    # Chạy lệnh ngoài chỉ để kiểm tra, bỏ qua stderr. Trên PowerShell 5.1, "2>$null" cộng với
    # ErrorActionPreference=Stop sẽ biến stderr (vd traceback "No module named torch") thành lỗi dừng script.
    $exe = $args[0]; $rest = @($args | Select-Object -Skip 1)
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { $out = & $exe @rest 2>$null; $code = $LASTEXITCODE } catch { $out = $null; $code = 1 }
    finally { $ErrorActionPreference = $old }
    return [pscustomobject]@{ Code = $code; Out = $out }
}

# -----------------------------------------------------------------------------
# 1. Thư mục rỗng cho dataset / kết quả (bị .gitignore nên clone về sẽ không có)
# -----------------------------------------------------------------------------
Step "Tạo cấu trúc thư mục"
$dirs = @(
    "datasets",
    "datasets\yolo_dataset_unified\train\images",
    "datasets\yolo_dataset_unified\train\labels",
    "datasets\yolo_dataset_unified\val\images",
    "datasets\yolo_dataset_unified\val\labels",
    "runs",
    "weights"
)
foreach ($d in $dirs) {
    $p = Join-Path $Root $d
    if (-not (Test-Path $p)) { New-Item -ItemType Directory -Path $p | Out-Null; Ok "Tạo $d" }
    else { Ok "Đã có $d" }
}
Write-Host @"
    Đặt dataset theo MỘT trong hai cách:
      a) Copy file zip vào:      datasets\yolo_dataset_unified.zip  (script train tự giải nén)
      b) Copy ảnh/nhãn thẳng vào: datasets\yolo_dataset_unified\{train,val}\{images,labels}
         + file data.yaml đặt tại datasets\yolo_dataset_unified\data.yaml
"@

if ($SkipInstall) { Step "Bỏ qua cài đặt (-SkipInstall). Xong."; exit 0 }

# -----------------------------------------------------------------------------
# 2. Kiểm tra GPU driver
# -----------------------------------------------------------------------------
Step "Kiểm tra NVIDIA driver"
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    Ok "Tìm thấy GPU"
} else {
    Warn "Không có nvidia-smi. Cần cài NVIDIA driver (>= 570 cho RTX 50-series) trước khi train."
}

# -----------------------------------------------------------------------------
# 3. Tìm hoặc cài Python
# -----------------------------------------------------------------------------
Step "Tìm Python $Major.$Minor"
$candidates = @(
    "C:\Program Files\Python$Tag\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python$Tag\python.exe"
)
$Py = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Py -and (Get-Command py -ErrorAction SilentlyContinue)) {
    $r = Probe py "-$Major.$Minor" -c "import sys; print(sys.executable)"
    if ($r.Code -eq 0 -and $r.Out) { $Py = "$($r.Out)".Trim() }
}

if (-not $Py) {
    $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator)
    $installer = Join-Path $env:TEMP "python-$PythonVersion-amd64.exe"
    $url = "https://www.python.org/ftp/python/$PythonVersion/python-$PythonVersion-amd64.exe"
    Write-Host "    Đang tải $url"
    Invoke-WebRequest -Uri $url -OutFile $installer -UseBasicParsing
    if ($isAdmin) {
        $target = "C:\Program Files\Python$Tag"
        $argsList = "/quiet InstallAllUsers=1 PrependPath=1 Include_pip=1 Include_test=0 TargetDir=`"$target`""
    } else {
        Warn "Không chạy quyền Admin -> cài Python cho user hiện tại."
        $target = "$env:LOCALAPPDATA\Programs\Python\Python$Tag"
        $argsList = "/quiet InstallAllUsers=0 PrependPath=1 Include_pip=1 Include_test=0 TargetDir=`"$target`""
    }
    $proc = Start-Process $installer -ArgumentList $argsList -Wait -PassThru
    Remove-Item $installer -Force -ErrorAction SilentlyContinue
    if ($proc.ExitCode -ne 0) { throw "Cài Python thất bại (exit $($proc.ExitCode))" }
    $Py = Join-Path $target "python.exe"
}
Ok "Python: $Py ($(& $Py --version))"

# -----------------------------------------------------------------------------
# 4. Virtual env riêng cho project (không đụng Python hệ thống)
# -----------------------------------------------------------------------------
Step "Tạo virtual env .venv"
if ($Recreate -and (Test-Path $Venv)) { Remove-Item $Venv -Recurse -Force; Ok "Đã xoá .venv cũ" }
if (-not (Test-Path $VenvPy)) { Run $Py -m venv $Venv; Ok "Tạo $Venv" } else { Ok "Đã có .venv" }
Run $VenvPy -m pip install --upgrade pip --quiet

# -----------------------------------------------------------------------------
# 5. PyTorch CUDA TRƯỚC, rồi mới tới ultralytics (tránh pip kéo torch CPU từ PyPI)
# -----------------------------------------------------------------------------
Step "Cài PyTorch ($Cuda)"
$hasCudaTorch = (Probe $VenvPy -c "import torch,sys; sys.exit(0 if torch.version.cuda else 1)").Code -eq 0
if ($hasCudaTorch) {
    Ok "Đã có torch CUDA, bỏ qua (dùng -Recreate để cài lại)"
} else {
    # Nếu lỡ có torch bản CPU, pip coi là "đã thoả" và không cài bản CUDA -> gỡ trước.
    Probe $VenvPy -m pip uninstall -y torch torchvision | Out-Null
    Run $VenvPy -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$Cuda"
}

Step "Cài thư viện từ requirements.txt"
Run $VenvPy -m pip install -r (Join-Path $Root "requirements.txt")

# -----------------------------------------------------------------------------
# 6. Kiểm tra cuối
# -----------------------------------------------------------------------------
Step "Kiểm tra môi trường"
$check = @'
import torch, ultralytics
print(f"PyTorch    : {torch.__version__} (CUDA {torch.version.cuda})")
print(f"Ultralytics: {ultralytics.__version__}")
ok = torch.cuda.is_available()
print(f"CUDA Avail : {ok}")
if ok:
    p = torch.cuda.get_device_properties(0)
    sm = f"sm_{p.major}{p.minor}"
    print(f"GPU 0      : {p.name} | {p.total_memory/1024**3:.1f} GB | {sm}")
    if sm not in torch.cuda.get_arch_list():
        raise SystemExit(f"Torch khong ho tro {sm}: {torch.cuda.get_arch_list()}")
else:
    raise SystemExit("Khong nhan GPU")
'@
# Ghi ra file tạm: PowerShell 5.1 làm mất dấu " khi truyền chuỗi -c nhiều dòng sang python.
$checkFile = Join-Path $env:TEMP "yolo_check_env.py"
Set-Content -Path $checkFile -Value $check -Encoding ASCII
Run $VenvPy $checkFile
Remove-Item $checkFile -Force -ErrorAction SilentlyContinue

# -----------------------------------------------------------------------------
# 7. Tải sẵn weights vào weights\ (để train được khi server mất mạng)
# -----------------------------------------------------------------------------
if (-not $SkipWeights) {
    try { & (Join-Path $Root "download_weights.ps1") }
    catch { Warn "Tải weights lỗi: $($_.Exception.Message). Chạy lại .\download_weights.ps1 sau, hoặc để train tự tải." }
}

# Đánh dấu cài đặt thành công: train.bat dựa vào file này để biết có cần chạy lại setup hay không.
Set-Content -Path (Join-Path $Venv ".setup_ok") -Value (Get-Date -Format o) -Encoding ASCII

Step "HOÀN TẤT"
Write-Host @"
    Chạy train:
      .\.venv\Scripts\python.exe train_unified.py
      .\.venv\Scripts\python.exe train_unified.py --resume
"@ -ForegroundColor Green
