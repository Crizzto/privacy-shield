# Desinstala Privacy Shield. Conserva tus ajustes/rostro en %APPDATA%\PrivacyShield salvo que uses -Purge.
param([switch]$Purge)
$ErrorActionPreference = "SilentlyContinue"
$InstallDir = Join-Path $env:LOCALAPPDATA "Programs\PrivacyShield"
$UserDir = Join-Path $env:APPDATA "PrivacyShield"

Get-Process PrivacyShield | Stop-Process -Force
Start-Sleep -Milliseconds 600
Remove-Item (Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Startup\Privacy Shield.lnk") -Force
Remove-Item (Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Privacy Shield") -Recurse -Force
Remove-Item "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\PrivacyShield" -Recurse -Force
if ($Purge) { Remove-Item $UserDir -Recurse -Force }

# This script lives inside $InstallDir, so delete the folder from a detached process after we exit.
Start-Process cmd.exe -ArgumentList "/c timeout /t 2 /nobreak >nul & rmdir /s /q `"$InstallDir`"" -WindowStyle Hidden
Write-Host "Privacy Shield desinstalado."
