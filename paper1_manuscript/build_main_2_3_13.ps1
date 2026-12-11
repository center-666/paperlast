# MiKTeX can write maintenance notices to stderr after a successful run.
# Check the native exit codes after every build step.
$ErrorActionPreference = "Continue"
$previousLocation = Get-Location
$previousTexInputs = $env:TEXINPUTS
$previousBstInputs = $env:BSTINPUTS
$previousBibInputs = $env:BIBINPUTS
$vendorPath = Join-Path $PSScriptRoot "vendor/elsarticle"
$jobName = "main_2_3_13"
try {
    Set-Location $PSScriptRoot
    $env:TEXINPUTS = "$vendorPath;$previousTexInputs"
    $env:BSTINPUTS = "$vendorPath;$previousBstInputs"
    $env:BIBINPUTS = "$PSScriptRoot;$previousBibInputs"
    & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error "-jobname=$jobName" main.tex
    if ($LASTEXITCODE -ne 0) { throw "First pdfLaTeX pass failed, see $jobName.log" }
    & bibtex $jobName
    if ($LASTEXITCODE -ne 0) { throw "BibTeX failed" }
    & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error "-jobname=$jobName" main.tex
    if ($LASTEXITCODE -ne 0) { throw "Second pdfLaTeX pass failed" }
    & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error "-jobname=$jobName" main.tex
    if ($LASTEXITCODE -ne 0) { throw "Final pdfLaTeX pass failed" }
    & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error supplement_main_2_3_13.tex
    if ($LASTEXITCODE -ne 0) { throw "Supplement build failed" }
    & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error supplement_main_2_3_13.tex
    if ($LASTEXITCODE -ne 0) { throw "Supplement final build failed" }
    Get-Item "$jobName.pdf","supplement_main_2_3_13.pdf" | Select-Object FullName,Length,LastWriteTime
}
finally {
    Set-Location $previousLocation
    $env:TEXINPUTS = $previousTexInputs
    $env:BSTINPUTS = $previousBstInputs
    $env:BIBINPUTS = $previousBibInputs
}
