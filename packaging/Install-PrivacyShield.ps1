# Instala Privacy Shield para el usuario actual (sin admin):
#   - Programa en  %LOCALAPPDATA%\Programs\PrivacyShield
#   - Tus ajustes y tu rostro en %APPDATA%\PrivacyShield (se conservan al reinstalar)
#   - Accesos en el menú Inicio, arranque automático con Windows y entrada en "Aplicaciones instaladas"
param(
    [switch]$NoAutostart,
    [switch]$NoLaunch
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Dist = Join-Path $Root "dist\PrivacyShield"
$InstallDir = Join-Path $env:LOCALAPPDATA "Programs\PrivacyShield"
$UserDir = Join-Path $env:APPDATA "PrivacyShield"
$Exe = Join-Path $InstallDir "PrivacyShield.exe"
$StartMenu = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Privacy Shield"
$StartupLnk = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Startup\Privacy Shield.lnk"

if (-not (Test-Path (Join-Path $Dist "PrivacyShield.exe"))) {
    Write-Error "No existe $Dist. Primero corre packaging\Build-PrivacyShield.ps1"
}

# 1. Cerrar instancia previa (actualización)
Get-Process PrivacyShield -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Milliseconds 600

# 2. Copiar programa
New-Item -ItemType Directory -Force $InstallDir | Out-Null
robocopy $Dist $InstallDir /MIR /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { Write-Error "robocopy falló ($LASTEXITCODE)" }
Copy-Item (Join-Path $Root "packaging\Uninstall-PrivacyShield.ps1") $InstallDir -Force

# 3. Migrar tus ajustes y tu rostro desde la carpeta del proyecto (solo la primera vez)
New-Item -ItemType Directory -Force (Join-Path $UserDir "data") | Out-Null
$marker = Join-Path $UserDir ".migrated"
$projCfg = Join-Path $Root "config.json"
if ((Test-Path $projCfg) -and -not (Test-Path $marker)) {
    $cfg = Get-Content $projCfg -Raw -Encoding UTF8 | ConvertFrom-Json
    # Rutas vacías => el programa usa los modelos incluidos y %APPDATA%\PrivacyShield\data
    foreach ($k in "model_path", "recognizer_model_path", "owner_face_path") {
        if ($cfg.PSObject.Properties[$k]) { $cfg.$k = "" }
    }
    $json = $cfg | ConvertTo-Json -Depth 5
    [IO.File]::WriteAllText((Join-Path $UserDir "config.json"), $json, (New-Object Text.UTF8Encoding($false)))
    Set-Content $marker "ok"
}
$projFace = Join-Path $Root "data\owner_face.npy"
$userFace = Join-Path $UserDir "data\owner_face.npy"
if ((Test-Path $projFace) -and -not (Test-Path $userFace)) { Copy-Item $projFace $userFace }

# 4. Accesos directos
$sh = New-Object -ComObject WScript.Shell
function New-Shortcut($path, $target, $arguments, $desc) {
    $l = $sh.CreateShortcut($path)
    $l.TargetPath = $target
    $l.Arguments = $arguments
    $l.WorkingDirectory = $InstallDir
    $l.IconLocation = "$Exe,0"
    $l.Description = $desc
    $l.Save()
}
New-Item -ItemType Directory -Force $StartMenu | Out-Null
New-Shortcut (Join-Path $StartMenu "Privacy Shield.lnk") $Exe "" "Privacy Shield (anti-mirones + presencia)"
New-Shortcut (Join-Path $StartMenu "Registrar mi rostro.lnk") $Exe "--enroll --wait-exit" "Registrar tu rostro para que solo tú desbloquees"
$ps = Join-Path $env:WINDIR "System32\WindowsPowerShell\v1.0\powershell.exe"
$uninst = "-NoProfile -ExecutionPolicy Bypass -File `"$InstallDir\Uninstall-PrivacyShield.ps1`""
New-Shortcut (Join-Path $StartMenu "Desinstalar Privacy Shield.lnk") $ps $uninst "Desinstalar Privacy Shield"
if ($NoAutostart) {
    Remove-Item $StartupLnk -ErrorAction SilentlyContinue
} else {
    New-Shortcut $StartupLnk $Exe "" "Privacy Shield (inicio automático)"
}

# 5. Entrada en Configuración > Aplicaciones instaladas (por usuario)
$key = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\PrivacyShield"
New-Item -Path $key -Force | Out-Null
$ver = "1.1.0"
$sizeKb = [int](((Get-ChildItem $InstallDir -Recurse | Measure-Object Length -Sum).Sum) / 1KB)
$props = @{
    DisplayName = "Privacy Shield"; DisplayVersion = $ver; DisplayIcon = "$Exe,0"
    InstallLocation = $InstallDir; UninstallString = "`"$ps`" $uninst"; NoModify = 1; NoRepair = 1
    EstimatedSize = $sizeKb
}
foreach ($k in $props.Keys) {
    $type = if ($props[$k] -is [int]) { "DWord" } else { "String" }
    New-ItemProperty -Path $key -Name $k -Value $props[$k] -PropertyType $type -Force | Out-Null
}

Write-Host "Privacy Shield instalado en $InstallDir"
Write-Host "Ajustes y rostro en $UserDir"
if (-not (Test-Path $userFace)) {
    Write-Host "Falta registrar tu rostro: menú Inicio > Privacy Shield > Registrar mi rostro (o desde el icono de la bandeja)."
}
if (-not $NoLaunch) { Start-Process $Exe }
