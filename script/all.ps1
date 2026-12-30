param(
    [ValidateSet('PatchTST','TimeMixer','DLinear','TimeXer','iTransformer','TimesNet')]
    [string] $Reference = 'PatchTST',
    [string] $Data = 'data/example.csv',
    [double] $Capacity = 1,
    [int] $Epochs = 1,
    [string] $Output = "runs/all_$Reference"
)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Join-Path $PSScriptRoot '..')
try {
    python run.py train --data $Data --capacity $Capacity --models PatchTST TimeMixer iTransformer DLinear TimeXer TimesNet --reference $Reference --horizons 16 48 96 --epochs $Epochs --out $Output
    if ($LASTEXITCODE -ne 0) { throw "Run failed with status $LASTEXITCODE" }
} finally {
    Pop-Location
}
