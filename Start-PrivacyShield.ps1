param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ArgsPassThrough
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Launcher = Join-Path $Root "privacy_shield.py"

if (-not (Test-Path $Python)) {
    Write-Error "No se encontró el entorno virtual en $Python"
    exit 1
}

& $Python $Launcher @ArgsPassThrough
exit $LASTEXITCODE
