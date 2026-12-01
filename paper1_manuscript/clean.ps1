$ErrorActionPreference = "Stop"
$generatedFiles = @(
    "main.aux",
    "main.bbl",
    "main.blg",
    "main.fdb_latexmk",
    "main.fls",
    "main.log",
    "main.out",
    "main.pdf",
    "main.synctex.gz",
    "main.toc"
)

foreach ($relativePath in $generatedFiles) {
    $resolvedPath = Join-Path (Get-Location).Path $relativePath
    if ((Test-Path -LiteralPath $resolvedPath -PathType Leaf) -and
        (Split-Path -Parent $resolvedPath) -eq (Get-Location).Path) {
        Remove-Item -LiteralPath $resolvedPath -Force
    }
}
