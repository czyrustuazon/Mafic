param([string]$Builds = "cuda,vulkan", [string]$Ncmoe = "9,10,11,12", [string]$Extra = "", [string]$Tag = "base")
# llama-batched-bench sweep at the 16 GB cap (M13). Logs each run plus peak VRAM over baseline.
$model = "C:\Users\Zepse\Documents\Blossom\Brains\models\coding\Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"
$bins = @{ cuda = "C:\Users\Zepse\Documents\Blossom\Brains\runtime\llama-batched-bench.exe"; vulkan = "C:\Users\Zepse\Documents\llama-vulkan-b12032\bin\llama-batched-bench.exe" }
$out = Join-Path $PSScriptRoot "sweep"
New-Item -ItemType Directory -Force $out | Out-Null
$base = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
foreach ($b in $Builds.Split(",")) {
  foreach ($n in $Ncmoe.Split(",")) {
    $name = "$b-ncmoe$n-$Tag"
    $log = Join-Path $out "$name.txt"
    $mem = Join-Path $out "$name.mem"
    $smi = Start-Process nvidia-smi -ArgumentList "--query-gpu=memory.used","--format=csv,noheader,nounits","-lms","250" -RedirectStandardOutput $mem -NoNewWindow -PassThru
    $args = @("-m", $model, "-ngl", "99", "-ncmoe", $n, "-c", "16640", "-npp", "128", "-ntg", "128", "-npl", "1,8,16,32,64") + ($Extra.Split(" ", [StringSplitOptions]::RemoveEmptyEntries))
    & $bins[$b] @args *> $log
    Stop-Process -Id $smi.Id -Force
    $peak = (Get-Content $mem | Where-Object { $_ -match '^\d+$' } | ForEach-Object { [int]$_ } | Measure-Object -Maximum).Maximum
    "=== $name  peak VRAM over baseline: {0:N2} GiB" -f (($peak - $base) / 1024)
    Get-Content $log | Select-String '^\|\s+\d'
  }
}
