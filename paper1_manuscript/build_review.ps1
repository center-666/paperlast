param([string]$JobName = 'main_2_3_8')
$ErrorActionPreference = 'Stop'
if ($JobName -notmatch '^[a-zA-Z0-9_-]+$' -or $JobName -in @('main','main_2_3_7')) { throw 'Choose a new revision PDF name.' }
Push-Location $PSScriptRoot
$previousTex = $env:TEXINPUTS
$previousBst = $env:BSTINPUTS
try {
    $vendor = Join-Path $PSScriptRoot 'vendor/elsarticle'
    $env:TEXINPUTS = "$vendor;$previousTex"
    $env:BSTINPUTS = "$vendor;$previousBst"
    & pdflatex -interaction=batchmode -halt-on-error "-jobname=$JobName" main.tex
    if ($LASTEXITCODE) { throw 'First LaTeX pass failed.' }
    & bibtex $JobName
    if ($LASTEXITCODE) { throw 'BibTeX failed.' }
    foreach ($pass in 2,3) {
        & pdflatex -interaction=batchmode -halt-on-error "-jobname=$JobName" main.tex
        if ($LASTEXITCODE) { throw "LaTeX pass $pass failed." }
    }
    & pdfinfo "$JobName.pdf" | Select-String 'Pages|Page size'
}
finally {
    $env:TEXINPUTS = $previousTex
    $env:BSTINPUTS = $previousBst
    Pop-Location
}
