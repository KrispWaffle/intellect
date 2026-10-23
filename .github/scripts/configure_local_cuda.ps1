param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('ci-cuda', 'benchmark')]
    [string]$Preset
)

$ErrorActionPreference = 'Stop'
foreach ($name in @('INTELLECT_GPU_CUDA_ROOT', 'INTELLECT_GPU_CC', 'INTELLECT_GPU_CLANG', 'INTELLECT_GPU_PYTHON')) {
    $value = [Environment]::GetEnvironmentVariable($name)
    if (!$value -or !(Test-Path -LiteralPath $value)) { throw "Missing runner prerequisite: $name" }
}
if (!$env:INTELLECT_GPU_GENERATOR) { throw 'Set INTELLECT_GPU_GENERATOR to the installed Visual Studio generator' }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cmake --version
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $env:INTELLECT_GPU_PYTHON --version
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $env:INTELLECT_GPU_CC --version
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $env:INTELLECT_GPU_CLANG --version
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$testCompiler = @()
if ($Preset -eq 'ci-cuda') {
    $testCompiler = @("-DINTELLECT_TEST_CC=$env:INTELLECT_GPU_CC", "-DINTELLECT_CLANG=$env:INTELLECT_GPU_CLANG",
                      "-DPython3_EXECUTABLE=$env:INTELLECT_GPU_PYTHON")
}
cmake --preset $Preset -G "$env:INTELLECT_GPU_GENERATOR" -A x64 `
    "-DCUDAToolkit_ROOT=$env:INTELLECT_GPU_CUDA_ROOT" `
    "-DINTELLECT_JIT_CC=$env:INTELLECT_GPU_CC" `
    "-DINTELLECT_JIT_CLANG=$env:INTELLECT_GPU_CLANG" @testCompiler
exit $LASTEXITCODE
