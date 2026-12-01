# เปิด/ปิด manga-animate (ComfyUI + เว็บ) ใต้ process-compose — config: ..\process-compose.yaml
#
#   powershell -ExecutionPolicy Bypass -File scripts\stack.ps1 up      เปิดทั้งหมดในหน้าต่างนี้ — ปิดหน้าต่าง / F10 = ปิดทั้งระบบ
#                                                                     (-NoShow = รันซ่อนเบื้องหลัง ปิดด้วย down)
#   ... stack.ps1 status            ตัวไหนเปิดอยู่ PID restart กี่ครั้ง
#   ... stack.ps1 attach            หน้าจอดูอย่างเดียว; q ออก ระบบยังรันต่อ
#   ... stack.ps1 logs comfyui      log สด (data\logs\<ชื่อ>.log)
#   ... stack.ps1 restart api       (มี start / stop <ชื่อ> ด้วย)
#   ... stack.ps1 open              เปิดหน้าเว็บ
#   ... stack.ps1 down              ปิดทั้งหมด
#
# ชื่อ: comfyui, api
# process-compose.exe: ตั้ง MANGA_ANIMATE_PROCESS_COMPOSE ได้ ไม่ตั้ง = ใช้ตัวเดียวกับระบบมังงะ

param(
    [Parameter(Position = 0)][ValidateSet("up", "down", "status", "attach", "logs", "restart", "start", "stop", "open")]
    [string]$Action = "status",
    [Parameter(Position = 1)][string]$Name,
    [switch]$NoShow
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Logs = Join-Path $Root "data\logs"
$PC   = $env:MANGA_ANIMATE_PROCESS_COMPOSE
if (-not $PC) { $PC = "C:\work\manga-translate-kumalume\tools\process-compose\process-compose.exe" }
$Port = 8095   # API ควบคุมของ process-compose (ระบบมังงะ 8099, china-series-subtitle 8097)
$Web  = "http://127.0.0.1:8020/"

if (-not (Test-Path $PC)) {
    throw "ไม่พบ process-compose ที่ $PC - โหลด process-compose_windows_amd64.zip จาก https://github.com/F1bonacc1/process-compose/releases แล้วตั้ง MANGA_ANIMATE_PROCESS_COMPOSE"
}
New-Item -ItemType Directory -Force $Logs | Out-Null

function Invoke-PC { & $PC @args --port $Port -L (Join-Path $Logs "process-compose-client.log") }

function Test-Port($port) {
    try { $c = New-Object Net.Sockets.TcpClient; $c.Connect("127.0.0.1", $port); $c.Close(); return $true } catch { return $false }
}

switch ($Action) {
    "up" {
        if (Test-Port $Port) {
            Write-Host "process-compose เปิดอยู่แล้ว (หน้าต่างนี้ดูอย่างเดียว ปิดแล้วระบบยังรันต่อ - ปิดระบบใช้ stack.ps1 down)"
            Invoke-PC process list -o wide
            if (-not $NoShow) { Invoke-PC attach }
            break
        }
        if (Test-Port 8188) { throw "port 8188 ถูกใช้อยู่ - มี ComfyUI เปิดค้างอยู่ ปิดก่อน" }
        if (Test-Port 8020) { throw "port 8020 ถูกใช้อยู่" }
        if (-not (Test-Path (Join-Path $Root ".venv\Scripts\python.exe"))) {
            Push-Location $Root; try { uv sync } finally { Pop-Location }
        }
        if (-not $NoShow) {
            $Host.UI.RawUI.WindowTitle = "manga-animate (ปิดหน้าต่างนี้ = ปิดระบบ)  เว็บ $Web"
            Push-Location $Root
            try { & $PC up --disable-dotenv --port $Port -L (Join-Path $Logs "process-compose.log") }
            finally { Pop-Location }
            break
        }
        Start-Process $PC -WorkingDirectory $Root -WindowStyle Hidden -ArgumentList @(
            "up", "-t=false", "--disable-dotenv", "--port", $Port, "-L", (Join-Path $Logs "process-compose.log")
        ) | Out-Null
        $deadline = (Get-Date).AddSeconds(20)
        while (-not (Test-Port $Port)) {
            if ((Get-Date) -gt $deadline) { throw "process-compose ไม่ขึ้น (ดู $Logs\process-compose.log)" }
            Start-Sleep -Seconds 1
        }
        Start-Sleep -Seconds 3
        Invoke-PC process list -o wide
        Write-Host "`nเว็บ: $Web   log: $Logs   (ปิด: stack.ps1 down)"
    }
    "down"    { Invoke-PC down }
    "status"  { if (Test-Port $Port) { Invoke-PC process list -o wide } else { Write-Host "process-compose ยังไม่ได้เปิด (stack.ps1 up)" } }
    "attach"  { Invoke-PC attach }
    "open"    { Start-Process $Web }
    "logs"    {
        if (-not $Name) { throw "ตัวไหน? เช่น stack.ps1 logs comfyui" }
        Get-Content (Join-Path $Logs "$Name.log") -Tail 60 -Wait -Encoding UTF8
    }
    default   {
        if (-not $Name) { throw "ตัวไหน? เช่น stack.ps1 $Action api" }
        Invoke-PC process $Action $Name
    }
}
