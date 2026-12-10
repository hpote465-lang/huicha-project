$ErrorActionPreference = 'Stop'
$url = "https://hf-mirror.com/datasets/wintonYF/SCB-Dataset/resolve/main/SCB_BowTurnHead_20250509/SCB_BowTurnHead_20250509.zip"
$out = "D:\huicha-project\data\demo\SCB_BowTurnHead_20250509.zip"
$tmp = "D:\huicha-project\data\demo\_parts"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$size = 315224668L
$n = 12
$chunk = [math]::Ceiling($size / $n)
$procs = @()
for ($i = 0; $i -lt $n; $i++) {
    $start = $i * $chunk
    $end = [math]::Min($size - 1, $start + $chunk - 1)
    $part = Join-Path $tmp ("part_{0:d2}" -f $i)
    if ((Test-Path -LiteralPath $part) -and ((Get-Item -LiteralPath $part).Length -eq ($end - $start + 1))) { continue }
    $args = @('-sL', '--retry', '3', '--max-time', '900', '-r', "$start-$end", '-o', $part, $url)
    $procs += Start-Process -FilePath 'curl.exe' -ArgumentList $args -PassThru -WindowStyle Hidden
}
$procs | Wait-Process -Timeout 1200
$ok = $true
for ($i = 0; $i -lt $n; $i++) {
    $start = $i * $chunk; $end = [math]::Min($size - 1, $start + $chunk - 1)
    $part = Join-Path $tmp ("part_{0:d2}" -f $i)
    $len = (Get-Item -LiteralPath $part -ErrorAction SilentlyContinue).Length
    $exp = $end - $start + 1
    Write-Host ("part_{0:d2} {1:N1}/{2:N1} MB {3}" -f $i, ($len/1MB), ($exp/1MB), $(if ($len -eq $exp) {'OK'} else {'BAD'}))
    if ($len -ne $exp) { $ok = $false }
}
if (-not $ok) { Write-Host 'INCOMPLETE'; exit 1 }
$dst = [System.IO.File]::Create($out)
try {
    for ($i = 0; $i -lt $n; $i++) {
        $part = Join-Path $tmp ("part_{0:d2}" -f $i)
        $bytes = [System.IO.File]::ReadAllBytes($part)
        $dst.Write($bytes, 0, $bytes.Length)
    }
} finally { $dst.Close() }
Write-Host ("merged {0:N1} MB" -f ((Get-Item -LiteralPath $out).Length/1MB))
python -c "import zipfile;z=zipfile.ZipFile(r'$out');print('zip entries:',len(z.namelist()));print('test:',z.testzip())"
