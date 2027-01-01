$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $repoRoot ".env"
$envVars = @{}

if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $parts = $line.Split("=", 2)
            $envVars[$parts[0].Trim()] = $parts[1].Trim()
        }
    }
}

$pythonExe = $envVars["PYTHON_EXE"]
if (-not $pythonExe -and $envVars["CONDA_ENV_PATH"]) {
    $pythonExe = Join-Path $envVars["CONDA_ENV_PATH"] "python.exe"
}
if (-not $pythonExe) {
    throw "PYTHON_EXE or CONDA_ENV_PATH must be set in .env"
}

$env:PYTHONPATH = Join-Path $repoRoot "src"
& $pythonExe @args
exit $LASTEXITCODE
