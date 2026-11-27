' Ejecuta Privacy Shield en segundo plano sin ventana de consola (icono en bandeja del sistema).
Dim fso, root, pythonw, script, shell
Set fso = CreateObject("Scripting.FileSystemObject")
root = fso.GetParentFolderName(WScript.ScriptFullName)
pythonw = root & "\.venv\Scripts\pythonw.exe"
script = root & "\privacy_shield.py"

Set shell = CreateObject("WScript.Shell")
shell.Run """" & pythonw & """ """ & script & """", 0, False
