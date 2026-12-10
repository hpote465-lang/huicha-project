# 慧察 · 匿名课堂行为分析系统 —— 一键启动
# 作用：启动后端 uvicorn(127.0.0.1:8000) + 前端 Vite(127.0.0.1:5174)，并自动打开看板。
# 用法：powershell -NoProfile -ExecutionPolicy Bypass -File start.ps1
#       双击 start.bat 等价；-NoFrontend 只启动后端（例如只跑 scripts\verify_online.mjs）；
#       -NoBrowser 启动后不自动打开浏览器（适合自动化/远程场景）。
[CmdletBinding()]
param(
    [switch]$NoFrontend,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot

# ---- 可按机器调整的配置 ------------------------------------------------------
$BackendPython = 'D:\ETest5\Python38\python.exe'   # 服务端解释器（fastapi/uvicorn/onnxruntime）
$BackendPort   = 8000
$FrontendPort  = 5174
$LogDir        = Join-Path $Root 'reports'

function Test-PortListening([int]$Port) {
    [bool](Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
}

# ---- 前置检查 ----------------------------------------------------------------
if (-not (Test-Path $BackendPython)) {
    Write-Host "[错误] 找不到服务端 Python：$BackendPython" -ForegroundColor Red
    Write-Host '        请编辑本文件顶部的 $BackendPython 变量后重试。'
    exit 1
}
if (-not (Test-Path (Join-Path $Root 'backend\server.py'))) {
    Write-Host "[错误] 未找到 backend\server.py，请把脚本放回项目根目录运行（当前 $Root）" -ForegroundColor Red
    exit 1
}
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

# 本机 PYTHONHOME 曾被污染成别的解释器的路径，任何解释器启动前先清空
$env:PYTHONHOME = ''
$env:PYTHONPATH = ''

# ---- 后端 --------------------------------------------------------------------
if (Test-PortListening $BackendPort) {
    Write-Host "[跳过] 端口 $BackendPort 已有后端在运行"
} else {
    Write-Host '[启动] 后端 uvicorn  http://127.0.0.1:8000   （日志 reports\server-stdout.log / server-stderr.log）'
    $backend = Start-Process -FilePath $BackendPython `
        -ArgumentList @('-m', 'uvicorn', 'server:app', '--host', '127.0.0.1', '--port', "$BackendPort") `
        -WorkingDirectory (Join-Path $Root 'backend') `
        -WindowStyle Hidden `
        -RedirectStandardOutput  (Join-Path $LogDir 'server-stdout.log') `
        -RedirectStandardError   (Join-Path $LogDir 'server-stderr.log') `
        -PassThru
    Set-Content -Path (Join-Path $LogDir 'backend.pid') -Value $backend.Id

    Write-Host '[等待] 健康检查中（首次推理需加载 YOLOX + RTMW 两个 ONNX 模型，可能较慢）…'
    $deadline = (Get-Date).AddSeconds(150)
    $healthy = $false
    while ((Get-Date) -lt $deadline) {
        if ($backend.HasExited) { break }
        try {
            $h = Invoke-RestMethod -Uri "http://127.0.0.1:$BackendPort/api/health" -TimeoutSec 3
            if ($h.ok -and $h.backend -eq 'rtmw_onnx') { $healthy = $true; break }
        } catch { Start-Sleep -Milliseconds 900 }
    }
    if (-not $healthy) {
        Write-Host "[失败] 后端 150 秒内未就绪，或感知后端不是 rtmw_onnx；请查看 $LogDir\server-stderr.log" -ForegroundColor Red
        exit 1
    }
    Write-Host '[就绪] 后端已上线，感知后端 = rtmw_onnx（真实 ONNX，非 Mock）'
}

# ---- 前端 --------------------------------------------------------------------
$openBrowser = $true
if ($NoFrontend) {
    Write-Host '[跳过] 前端（-NoFrontend）'
    $openBrowser = $false
} elseif (Test-PortListening $FrontendPort) {
    Write-Host "[跳过] 端口 $FrontendPort 已有前端在运行"
} else {
    if (-not (Test-Path (Join-Path $Root 'frontend\node_modules'))) {
        Write-Host '[提示] frontend\node_modules 不存在，先安装依赖（npm install）…'
        Push-Location (Join-Path $Root 'frontend')
        npm install
        Pop-Location
    }
    Write-Host '[启动] 前端 Vite  http://127.0.0.1:5174   （日志 reports\vite-stdout.log / vite-stderr.log）'
    $frontend = Start-Process -FilePath 'cmd.exe' `
        -ArgumentList @('/c', 'npm', 'run', 'dev', '--', '--host', '127.0.0.1', '--port', "$FrontendPort") `
        -WorkingDirectory (Join-Path $Root 'frontend') `
        -WindowStyle Hidden `
        -RedirectStandardOutput  (Join-Path $LogDir 'vite-stdout.log') `
        -RedirectStandardError   (Join-Path $LogDir 'vite-stderr.log') `
        -PassThru
    Set-Content -Path (Join-Path $LogDir 'frontend.pid') -Value $frontend.Id

    $deadline = (Get-Date).AddSeconds(90)
    while ((Get-Date) -lt $deadline -and -not (Test-PortListening $FrontendPort)) {
        Start-Sleep -Milliseconds 500
    }
    if (-not (Test-PortListening $FrontendPort)) {
        Write-Host "[警告] 前端 90 秒内未监听 $FrontendPort；请查看 $LogDir\vite-stderr.log" -ForegroundColor Yellow
        $openBrowser = $false
    } else {
        Write-Host '[就绪] 前端已上线'
    }
}

Write-Host ''
Write-Host '=============================================================='
Write-Host '  看板:      http://127.0.0.1:5174'
Write-Host '  后端:      http://127.0.0.1:8000   （API 文档 /docs）'
Write-Host '  在线验收:  node scripts\verify_online.mjs'
Write-Host '  停止:      双击 stop.bat（或 powershell -File stop.ps1）'
Write-Host '=============================================================='
if ($openBrowser -and -not $NoBrowser) { Start-Process 'http://127.0.0.1:5174' }
