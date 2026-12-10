$ErrorActionPreference = "Stop"
$previousLocation = Get-Location
$previousTexInputs = $env:TEXINPUTS
$previousBstInputs = $env:BSTINPUTS
$previousBibInputs = $env:BIBINPUTS
$vendorPath = Join-Path $PSScriptRoot "vendor/elsarticle"
$jobName = "main_2_3_11"
try {
    Set-Location $PSScriptRoot
    $env:TEXINPUTS = "$vendorPath;$previousTexInputs"
    $env:BSTINPUTS = "$vendorPath;$previousBstInputs"
    $env:BIBINPUTS = "$PSScriptRoot;$previousBibInputs"
    & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error "-jobname=$jobName" main.tex
    if ($LASTEXITCODE -ne 0) { throw "First pdfLaTeX pass failed" }
    & bibtex $jobName
    if ($LASTEXITCODE -ne 0) { throw "BibTeX failed" }
    & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error "-jobname=$jobName" main.tex
    if ($LASTEXITCODE -ne 0) { throw "Second pdfLaTeX pass failed" }
    & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error "-jobname=$jobName" main.tex
    if ($LASTEXITCODE -ne 0) { throw "Final pdfLaTeX pass failed" }
    Get-Item (Join-Path $PSScriptRoot "$jobName.pdf") | Select-Object FullName,Length,LastWriteTime
}
finally {
    Set-Location $previousLocation
    $env:TEXINPUTS = $previousTexInputs
    $env:BSTINPUTS = $previousBstInputs
    $env:BIBINPUTS = $previousBibInputs
}
