# 慧察 · 匿名课堂行为分析系统 —— 一键停止
# 作用：结束监听 8000（后端 uvicorn）与 5174（前端 Vite/node）的进程树，并确认端口释放。
# 用法：powershell -NoProfile -ExecutionPolicy Bypass -File stop.ps1（双击 stop.bat 等价）
[CmdletBinding()]
param()

$Root   = $PSScriptRoot
$LogDir = Join-Path $Root 'reports'
$ports  = 8000, 5174

foreach ($port in $ports) {
    $conns  = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    $procIds = @($conns | Select-Object -ExpandProperty OwningProcess -Unique)
    if (-not $procIds) {
        Write-Host "[空闲] 端口 $port 没有服务在运行"
        continue
    }
    foreach ($procId in $procIds) {
        if ($procId -eq $PID) { continue }
        $proc = Get-Process -Id $procId -ErrorAction SilentlyContinue
        $name = if ($proc) { $proc.ProcessName } else { '未知进程' }
        Write-Host ("[停止] 端口 {0} 上的 {1}（PID {2}）" -f $port, $name, $procId)
        # /T 连同子进程一起结束（处理 npm -> node 之类的进程树）
        taskkill /PID $procId /T /F 2>&1 | Out-Null
    }
}

# 兜底：PID 文件里记录的进程若仍存活也一并结束
foreach ($pidFile in @('backend.pid', 'frontend.pid')) {
    $f = Join-Path $LogDir $pidFile
    if (Test-Path $f) {
        $old = (Get-Content $f -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($old -match '^\d+$' -and "$old" -ne "$PID") {
            $proc = Get-Process -Id ([int]$old) -ErrorAction SilentlyContinue
            if ($proc) {
                Write-Host ("[兜底] 结束残留进程 {0}（PID {1}）" -f $proc.ProcessName, $old)
                taskkill /PID $old /T /F 2>&1 | Out-Null
            }
        }
        Remove-Item $f -ErrorAction SilentlyContinue
    }
}

Start-Sleep -Milliseconds 800
$failed = $false
foreach ($port in $ports) {
    if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {
        Write-Host "[警告] 端口 $port 仍有监听，请打开任务管理器手动排查" -ForegroundColor Yellow
        $failed = $true
    } else {
        Write-Host "[释放] 端口 $port 已空闲"
    }
}
if (-not $failed) { Write-Host '完成：慧察前后端均已停止。' }
