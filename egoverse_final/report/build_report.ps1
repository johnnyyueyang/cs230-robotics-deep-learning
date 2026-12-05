param(
  [string]$Tectonic = "tectonic",
  [switch]$Render
)
$ErrorActionPreference = "Stop"
$reportDir = $PSScriptRoot
& $Tectonic --untrusted --keep-logs (Join-Path $reportDir "main.tex")
if ($LASTEXITCODE -ne 0) { throw "Tectonic failed: $LASTEXITCODE" }
$pdf = Join-Path $reportDir "main.pdf"
if ($Render) {
  $renderDir = Join-Path $reportDir "rendered"
  New-Item -ItemType Directory -Force -Path $renderDir | Out-Null
  & pdftoppm -r 120 -png $pdf (Join-Path $renderDir "page")
  if ($LASTEXITCODE -ne 0) { throw "Poppler rendering failed: $LASTEXITCODE" }
}
Write-Output $pdf
