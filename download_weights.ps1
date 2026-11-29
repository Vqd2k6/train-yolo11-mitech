<#
.SYNOPSIS
  Tải sẵn weights YOLO11 vào weights\ (và font Arial cho biểu đồ) để train được cả khi server mất mạng.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\download_weights.ps1
  powershell -ExecutionPolicy Bypass -File .\download_weights.ps1 -Models yolo11l,yolo11x
  powershell -ExecutionPolicy Bypass -File .\download_weights.ps1 -Force     # tải lại dù đã có
#>
param(
    # yolo11n luôn được tải kèm: Ultralytics dùng nó để kiểm tra AMP trước khi train.
    [string[]]$Models = @("yolo11l"),
    [string]$Release = "v8.3.0",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$WeightsDir = Join-Path $PSScriptRoot "weights"
New-Item -ItemType Directory -Path $WeightsDir -Force | Out-Null

function Get-Asset {
    param([string]$Url, [string]$Dest, [long]$MinBytes)
    $name = Split-Path $Dest -Leaf
    if ((Test-Path $Dest) -and -not $Force -and (Get-Item $Dest).Length -ge $MinBytes) {
        Write-Host "    [OK] Đã có $name ($([math]::Round((Get-Item $Dest).Length / 1MB, 1)) MB)" -ForegroundColor Green
        return
    }
    Write-Host "    Đang tải $name ..."
    $part = "$Dest.part"   # tải ra file tạm: mất mạng giữa chừng sẽ không để lại file .pt hỏng
    for ($i = 1; $i -le 3; $i++) {
        try {
            Invoke-WebRequest -Uri $Url -OutFile $part -UseBasicParsing
            break
        } catch {
            if ($i -eq 3) { throw "Tải $name thất bại sau 3 lần: $($_.Exception.Message)" }
            Write-Host "    [!] Lỗi, thử lại ($i/3)..." -ForegroundColor Yellow
            Start-Sleep -Seconds (3 * $i)
        }
    }
    $size = (Get-Item $part).Length
    if ($size -lt $MinBytes) {
        Remove-Item $part -Force
        throw "File $name tải về quá nhỏ ($size bytes), có thể bị chặn mạng/proxy."
    }
    Move-Item $part $Dest -Force
    Write-Host "    [OK] $name ($([math]::Round($size / 1MB, 1)) MB)" -ForegroundColor Green
}

Write-Host "`n==> Tải weights vào $WeightsDir" -ForegroundColor Cyan
# Khi gọi qua "powershell -File", "-Models yolo11l,yolo11x" đến dưới dạng MỘT chuỗi -> tự tách dấu phẩy.
$all = @($Models) + "yolo11n" | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() -replace '\.pt$', '' } |
    Where-Object { $_ } | Select-Object -Unique
foreach ($m in $all) {
    Get-Asset -Url "https://github.com/ultralytics/assets/releases/download/$Release/$m.pt" `
              -Dest (Join-Path $WeightsDir "$m.pt") -MinBytes 1MB
}

# Ultralytics tìm font tại %APPDATA%\Ultralytics (dùng khi vẽ biểu đồ/confusion matrix).
Write-Host "`n==> Tải font Arial.ttf cho biểu đồ" -ForegroundColor Cyan
$FontDir = Join-Path $env:APPDATA "Ultralytics"
New-Item -ItemType Directory -Path $FontDir -Force | Out-Null
Get-Asset -Url "https://github.com/ultralytics/assets/releases/download/v0.0.0/Arial.ttf" `
          -Dest (Join-Path $FontDir "Arial.ttf") -MinBytes 100KB

Write-Host "`n==> Xong. train_unified.py sẽ tự dùng weights\yolo11l.pt." -ForegroundColor Green
