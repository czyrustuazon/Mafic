# M15 repro (Windows PowerShell): build, run the tests, then check correctness and
# throughput against the expected bands in repro/manifest.json.
# Usage: repro\run.ps1 --models <dir with the GGUFs> [--suite 8b|30b-16g] [--runs N]
#        [--skip-tests] [any other vulkan-llm-repro option]
# No $ErrorActionPreference = "Stop": Windows PowerShell 5.1 turns a native program's stderr
# (cargo's progress lines) into terminating errors when output is redirected. Exit codes are
# checked explicitly instead.
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$skipTests = $args -contains "--skip-tests"
$rest = @($args | Where-Object { $_ -ne "--skip-tests" })

$glslc = $null
if ($env:VULKAN_SDK) {
    $candidate = Join-Path $env:VULKAN_SDK "Bin\glslc.exe"
    if (Test-Path $candidate) { $glslc = $candidate }
}
if (-not $glslc -and -not (Get-Command glslc -ErrorAction SilentlyContinue)) {
    Write-Host "glslc not found: install the LunarG Vulkan SDK and set VULKAN_SDK"
    exit 2
}

cargo build --release --workspace
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if (-not $skipTests) {
    cargo test --release --workspace
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& (Join-Path $root "target\release\vulkan-llm-repro.exe") @rest
exit $LASTEXITCODE
