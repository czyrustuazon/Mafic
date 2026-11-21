# Optional: compile shaders with LunarG glslc when VULKAN_SDK is set.
param(
    [string]$Shader = "crates\runtime\shaders\vector_add.comp",
    [string]$Out = "shaders\spv\vector_add.spv"
)

if (-not $env:VULKAN_SDK) {
    Write-Error "Set VULKAN_SDK to your LunarG SDK install path."
    exit 1
}

$glslc = Join-Path $env:VULKAN_SDK "Bin\glslc.exe"
if (-not (Test-Path $glslc)) {
    Write-Error "glslc not found at $glslc"
    exit 1
}

New-Item -ItemType Directory -Force -Path (Split-Path $Out) | Out-Null
& $glslc -fshader-stage=compute $Shader -o $Out
Write-Host "Wrote $Out"