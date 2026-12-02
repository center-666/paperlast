$ErrorActionPreference = "Stop"
$texInputsBackup = $env:TEXINPUTS
$bibInputsBackup = $env:BSTINPUTS
$vendorPath = Join-Path $PSScriptRoot "vendor/elsarticle"
$env:TEXINPUTS = "$vendorPath;$texInputsBackup"
$env:BSTINPUTS = "$vendorPath;$bibInputsBackup"

$requiredFiles = @(
    "main.tex",
    "refs.bib",
    "vendor/elsarticle/elsarticle.cls",
    "vendor/elsarticle/elsarticle-num.bst",
    "sections/00_abstract.tex",
    "sections/01_introduction.tex",
    "sections/02_problem_and_detectability.tex",
    "sections/03_scheduling_optimality.tex",
    "sections/04_scanner_interface.tex",
    "sections/05_experiments.tex",
    "sections/06_estimation_and_limitations.tex",
    "sections/07_conclusion.tex"
)

foreach ($relativePath in $requiredFiles) {
    if (-not (Test-Path -LiteralPath $relativePath -PathType Leaf)) {
        throw "Required manuscript source is missing: $relativePath"
    }
}

& (Join-Path $PSScriptRoot "scripts/generate_diagrams.ps1")
if ($LASTEXITCODE -ne 0) {
    throw "The mechanism-diagram generation failed with exit code $LASTEXITCODE"
}

& pdflatex -interaction=nonstopmode -halt-on-error -file-line-error main.tex
if ($LASTEXITCODE -ne 0) {
    throw "The first pdflatex pass failed with exit code $LASTEXITCODE"
}

$citationPresent = Select-String -Path "main.aux" -Pattern '\\citation|\\abx@aux@cite' -Quiet
if ($citationPresent) {
    & bibtex main
    if ($LASTEXITCODE -ne 0) {
        throw "BibTeX failed with exit code $LASTEXITCODE"
    }
}

& pdflatex -interaction=nonstopmode -halt-on-error -file-line-error main.tex
if ($LASTEXITCODE -ne 0) {
    throw "The second pdflatex pass failed with exit code $LASTEXITCODE"
}

& pdflatex -interaction=nonstopmode -halt-on-error -file-line-error main.tex
if ($LASTEXITCODE -ne 0) {
    throw "The final pdflatex pass failed with exit code $LASTEXITCODE"
}

if (-not (Test-Path -LiteralPath "main.pdf" -PathType Leaf)) {
    throw "pdflatex completed without producing main.pdf"
}

Get-Item -LiteralPath "main.pdf" | Select-Object FullName, Length, LastWriteTime

$env:TEXINPUTS = $texInputsBackup
$env:BSTINPUTS = $bibInputsBackup
