# Compila Privacy Shield como programa de Windows (carpeta dist\PrivacyShield con PrivacyShield.exe).
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Py = Join-Path $Root ".venv\Scripts\python.exe"
Set-Location $Root

& $Py packaging\make_icon.py packaging\shield.ico
if ($LASTEXITCODE) { exit $LASTEXITCODE }

# --onedir (no --onefile): 1 solo proceso, arranque instantáneo, sin descomprimir a %TEMP% cada vez.
& $Py -m PyInstaller --noconfirm --clean --onedir --windowed `
    --name PrivacyShield `
    --icon "$Root\packaging\shield.ico" `
    --paths "$Root\src" `
    --add-data "$Root\models;models" `
    --distpath dist --workpath build --specpath build `
    --exclude-module tkinter --exclude-module unittest --exclude-module pydoc `
    --exclude-module pytest --exclude-module _pytest --exclude-module pygments `
    --exclude-module doctest --exclude-module lib2to3 --exclude-module sqlite3 `
    "$Root\packaging\app_entry.py"
if ($LASTEXITCODE) { exit $LASTEXITCODE }

# El plugin FFmpeg de OpenCV solo sirve para archivos de video; la webcam usa DirectShow/MSMF.
Get-ChildItem dist\PrivacyShield -Recurse -Filter "opencv_videoio_ffmpeg*.dll" | Remove-Item -Force
$mb = [math]::Round(((Get-ChildItem dist\PrivacyShield -Recurse | Measure-Object Length -Sum).Sum / 1MB), 1)
Write-Host "OK -> dist\PrivacyShield\PrivacyShield.exe ($mb MB en disco)"
