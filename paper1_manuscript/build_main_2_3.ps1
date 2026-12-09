param([ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$JobName = "main_2_3_7")

$ErrorActionPreference = "Stop"
$previousLocation = Get-Location
$previousTexInputs = $env:TEXINPUTS
$previousBstInputs = $env:BSTINPUTS
$previousBibInputs = $env:BIBINPUTS
$vendorPath = Join-Path $PSScriptRoot "vendor/elsarticle"

try {
    Set-Location $PSScriptRoot
    $env:TEXINPUTS = "$vendorPath;$previousTexInputs"
    $env:BSTINPUTS = "$vendorPath;$previousBstInputs"
    $env:BIBINPUTS = "$PSScriptRoot;$previousBibInputs"

    & uv run --offline --no-project --with numpy --with scipy --with matplotlib --with mpmath python -B scripts/summarize_unified_benchmark.py
    if ($LASTEXITCODE -ne 0) { throw 'Unified benchmark data or figure generation failed' }

    $figureBuild = Join-Path $PSScriptRoot '.revision_backups/final_trial_revision_20261208'
    New-Item -ItemType Directory -Path $figureBuild -Force | Out-Null
    foreach ($figureName in @('system_architecture', 'transition_topologies')) {
        $figureSource = "figures/${figureName}_standalone.tex"
        & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error "-output-directory=$figureBuild" $figureSource
        if ($LASTEXITCODE -ne 0) { throw "Figure build failed for $figureName" }
        Copy-Item -LiteralPath (Join-Path $figureBuild "${figureName}_standalone.pdf") -Destination (Join-Path $PSScriptRoot "figures/$figureName.pdf") -Force
    }

    & uv run --offline --no-project --with numpy --with matplotlib python scripts/generate_section5_figures.py
    if ($LASTEXITCODE -ne 0) { throw 'Section 5 figure generation failed' }

    & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error "-jobname=$jobName" main.tex
    if ($LASTEXITCODE -ne 0) { throw "First pdfLaTeX pass failed with exit code $LASTEXITCODE" }

    & bibtex $jobName
    if ($LASTEXITCODE -ne 0) { throw "BibTeX failed with exit code $LASTEXITCODE" }

    & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error "-jobname=$jobName" main.tex
    if ($LASTEXITCODE -ne 0) { throw "Second pdfLaTeX pass failed with exit code $LASTEXITCODE" }

    & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error "-jobname=$jobName" main.tex
    if ($LASTEXITCODE -ne 0) { throw "Final pdfLaTeX pass failed with exit code $LASTEXITCODE" }

    & uv run --offline --no-project --with numpy --with scipy python -B scripts/audit_unified_manuscript.py --job $JobName
    if ($LASTEXITCODE -ne 0) { throw 'Final PDF and evidence audit failed' }

    $pdfPath = Join-Path $PSScriptRoot "$jobName.pdf"
    if (-not (Test-Path -LiteralPath $pdfPath -PathType Leaf)) { throw "PDF was not produced" }
    if ((Get-Item -LiteralPath $pdfPath).Length -eq 0) { throw "PDF is empty" }
    Get-Item -LiteralPath $pdfPath | Select-Object FullName, Length, LastWriteTime
}
finally {
    Set-Location $previousLocation
    $env:TEXINPUTS = $previousTexInputs
    $env:BSTINPUTS = $previousBstInputs
    $env:BIBINPUTS = $previousBibInputs
}
