# Privacy Shield + Presencia Inteligente

Demonio **100% local y offline** (sin grabar ni guardar video) diseñado específicamente para laptops de recursos limitados (ej. Core i3 / 8 GB RAM), con consumo mínimo de CPU y RAM.

## Funcionalidades

1. **Anti-mirones automático:**
   - Detecta con **YuNet** (modelo local de 227 KB con 5 landmarks faciales) cuando aparece más de un rostro **mirando hacia la pantalla** (ignora personas pasando de perfil).
   - Difumina selectivamente únicamente las ventanas sensibles visibles (bancos, chats, correo, VS Code, gestores de contraseñas, navegación privada — personalizable en `config.json`) mediante **DWM Acrylic Blur** nativo de Windows 11.
   - Baja el brillo automáticamente usando IOCTL nativo (`\\.\LCD`, ~0.02 ms) y restaura exactamente tu brillo previo al despejarse.
   - Muestra una alerta discreta en la esquina superior derecha sin robar el foco.

2. **Presencia real:**
   - Al levantarte de la laptop (con un breve periodo de gracia anti-falsos positivos), pausa **solo** sesiones multimedia que estén reproduciéndose actualmente (usando WinRT `GlobalSystemMediaTransportControls`, sin encender música si estaba en silencio) y bloquea la pantalla (`LockWorkStation` o modo opcional `soft_lock`).
   - Cuando vuelves a sentarte frente a la pantalla, despierta el monitor automáticamente (y si usas `soft_lock`, retira la cortina al instante).
   - *Nota de seguridad de Windows:* En el modo predeterminado `windows_lock`, Windows exige tu PIN/contraseña/Windows Hello para desbloquear la sesión; el demonio despierta la pantalla al instante para que no tengas que tocar teclas. Si deseas desbloqueo automático sin PIN en entornos controlados, cambia `"lock_mode": "soft_lock"` en `config.json`.

3. **Postura y fatiga visual:**
   - Detecta si llevas demasiado tiempo muy cerca de la pantalla (calibrable desde el menú de bandeja: *"Calibrar postura actual"*).
   - Monitorea tu parpadeo en micro-recortes de ojos (sin re-ejecutar la red neuronal completa) para detectar fatiga visual si pasas mucho tiempo sin parpadear.
   - Avisa de forma sutil cambiando la temperatura de color de los **bordes** de la pantalla con un resplandor cálido click-through (0% CPU una vez renderizado en DWM).

## Arquitectura de ultra bajo consumo

- **Sin frameworks pesados:** Sin Electron, PyQt, MediaPipe, PyTorch ni Pillow; toda la UI (bandeja, blur acrílico, brillo de bordes y alertas) usa APIs nativas Win32 vía `ctypes`.
- **Single-thread + Windows 11 EcoQoS:** `cv2.setNumThreads(1)`, `BELOW_NORMAL_PRIORITY_CLASS` y `PROCESS_POWER_THROTTLING_EXECUTION_SPEED` (Modo Eficiencia de Windows 11).
- **Compuerta de movimiento (Motion Gate):** Compara mini-frames `64x48` (~0.05 ms) y omite inferencias YuNet cuando la escena está estática.
- **Perfiles adaptativos según batería (`power_mode: "auto"`):**
  - Corriente (AC) → `balanced` (~1.5 Hz)
  - Batería → `eco` (~1.0 Hz)
  - Batería ≤ 20% o Ahorro de batería → `ultra_eco` (~0.67 Hz, pausa muestreo de parpadeo)
- **Atajo global:** `Ctrl + Alt + Shift + P` pausa/reanuda al instante (al pausar libera la webcam completamente para Zoom/Meet/Teams).

## Cómo ejecutar

### En segundo plano (sin consola, recomendado)
Haz doble clic en **`Start-PrivacyShield.vbs`** o ejecuta:
```powershell
wscript.exe C:\Users\crist\privacy-shield\Start-PrivacyShield.vbs
```
Aparecerá un icono de escudo en la bandeja del sistema (clic derecho para menú de control, calibración y pruebas).

### Desde terminal (PowerShell)
```powershell
# Inicio normal con logs en consola
.\Start-PrivacyShield.ps1

# Prueba visual rápida de los overlays (4.5s, sin bloquear ni bajar brillo)
.\Start-PrivacyShield.ps1 --test-ui

# Medir consumo real de CPU y RAM en tu equipo durante 10 segundos
.\Start-PrivacyShield.ps1 --benchmark 10

# Forzar perfil Ultra-Eco o modo Soft-Lock
.\Start-PrivacyShield.ps1 --power ultra_eco --lock-mode soft_lock
```

## Pruebas automatizadas

```powershell
.\.venv\Scripts\pytest.exe -v
```

## Reconocimiento de tu rostro (solo tú desbloqueas)

Modelo SFace int8 local (`models/face_recognition_sface_2021dec_int8.onnx`, 9.9 MB). Solo corre sobre rostros
que YuNet ya detectó y re-verifica cada rostro seguido como máximo cada `identity_recheck_seconds`.

1. Registra tu cara (≈10 s, solo tú frente a la cámara):
   `powershell -ExecutionPolicy Bypass -File Start-PrivacyShield.ps1 --enroll`
   Para agregar muestras con otra luz o con lentes: `--enroll-add`.
   Tus datos quedan en `data/owner_face.npy` (128 números por muestra, nunca una foto).
2. Comportamiento:
   - **Desconocido frente a la PC y tú no estás** → bloqueo inmediato (`intruder_lock_enabled`).
   - **Desconocido mirando detrás de ti** → difumina ventanas y baja brillo; `lock_on_onlooker: true` además bloquea.
   - **Solo tu cara** despierta la pantalla / quita el soft-lock.
3. Ajuste fino: si a veces no te reconoce, baja `owner_match_threshold` (p. ej. 0.36) o corre `--enroll-add`;
   si confunde a otros contigo, súbelo (p. ej. 0.45).

## Programa instalable (.exe)

- Compilar: `powershell -ExecutionPolicy Bypass -File packaging\Build-PrivacyShield.ps1` → `dist\PrivacyShield\PrivacyShield.exe`
- Instalar (sin admin): `powershell -ExecutionPolicy Bypass -File packaging\Install-PrivacyShield.ps1`
  (`-NoAutostart` para que no arranque con Windows). Programa en `%LOCALAPPDATA%\Programs\PrivacyShield`,
  ajustes/rostro/log en `%APPDATA%\PrivacyShield`.
- Desinstalar: menú Inicio → Privacy Shield → Desinstalar (o Configuración → Aplicaciones). `-Purge` borra también tus datos.
