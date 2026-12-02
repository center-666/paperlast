$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$figureDirectory = Join-Path $projectRoot "figures"
$outputDirectory = Join-Path $env:TEMP "paper1_manuscript_diagram_build"
New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null

Push-Location $projectRoot
try {
    $diagramNames = @("system_architecture", "transition_topologies")
    foreach ($diagramName in $diagramNames) {
        $sourcePath = "figures/${diagramName}_standalone.tex"
        & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error `
            "-jobname=$diagramName" "-output-directory=$outputDirectory" $sourcePath
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to compile $sourcePath"
        }

        $compiledPdf = Join-Path $outputDirectory "$diagramName.pdf"
        if (-not (Test-Path -LiteralPath $compiledPdf -PathType Leaf)) {
            throw "Diagram compilation produced no PDF for $diagramName"
        }
        Copy-Item -LiteralPath $compiledPdf -Destination (Join-Path $figureDirectory "$diagramName.pdf") -Force
    }
}
finally {
    Pop-Location
}

Get-Item -LiteralPath (Join-Path $figureDirectory "system_architecture.pdf"),
    (Join-Path $figureDirectory "transition_topologies.pdf") |
    Select-Object Name, Length, LastWriteTime
