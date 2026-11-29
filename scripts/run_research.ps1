param([string]$Output = "data/results/research_v2", [switch]$SkipLlm, [string]$Model = "")
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $repoRoot
try {
    $env:PYTHONPATH = Join-Path $repoRoot "src"
    $pythonExe = Join-Path $repoRoot ".venv\Scripts\python.exe"
    & $pythonExe -m cmai.research --output $Output
    if ($LASTEXITCODE -ne 0) { throw "Detector experiment failed" }
    if (-not $SkipLlm) {
        if ($Model) {
            & $pythonExe -m cmai.reporting --root $Output --count 60 --model $Model
        } else {
            & $pythonExe -m cmai.reporting --root $Output --count 60
        }
        if ($LASTEXITCODE -ne 0) { throw "Reporting experiment failed" }
    }
    if (-not $SkipLlm) {
        & $pythonExe -m cmai.report_review --root $Output
        if ($LASTEXITCODE -ne 0) { throw "Narrative assessment failed" }
        & $pythonExe -m cmai.monitor --root $Output --revision 2 --reuse
        if ($LASTEXITCODE -ne 0) { throw "Daily reporting failed" }
    }
    & $pythonExe -m cmai.plots --root $Output
    if ($LASTEXITCODE -ne 0) { throw "Figure generation failed" }
    & $pythonExe -m cmai.writeup --root $Output
    if ($LASTEXITCODE -ne 0) { throw "Research report generation failed" }
} finally { Pop-Location }
