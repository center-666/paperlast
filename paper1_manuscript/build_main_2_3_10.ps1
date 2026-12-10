$ErrorActionPreference = "Stop"
$previousLocation = Get-Location
$previousTexInputs = $env:TEXINPUTS
$previousBstInputs = $env:BSTINPUTS
$previousBibInputs = $env:BIBINPUTS
$vendorPath = Join-Path $PSScriptRoot "vendor/elsarticle"
$jobName = "main_2_3_10"

try {
    Set-Location $PSScriptRoot
    $env:TEXINPUTS = "$vendorPath;$previousTexInputs"
    $env:BSTINPUTS = "$vendorPath;$previousBstInputs"
    $env:BIBINPUTS = "$PSScriptRoot;$previousBibInputs"

    & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error "-jobname=$jobName" main.tex
    if ($LASTEXITCODE -ne 0) { throw "First pdfLaTeX pass failed with exit code $LASTEXITCODE" }

    & bibtex $jobName
    if ($LASTEXITCODE -ne 0) { throw "BibTeX failed with exit code $LASTEXITCODE" }

    & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error "-jobname=$jobName" main.tex
    if ($LASTEXITCODE -ne 0) { throw "Second pdfLaTeX pass failed with exit code $LASTEXITCODE" }

    & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error "-jobname=$jobName" main.tex
    if ($LASTEXITCODE -ne 0) { throw "Final pdfLaTeX pass failed with exit code $LASTEXITCODE" }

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
