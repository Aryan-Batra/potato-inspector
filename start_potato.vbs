Set WshShell = CreateObject("WScript.Shell")
WshShell.Run "cmd /c python -m uvicorn app:app --app-dir C:\potato_app --host 127.0.0.1 --port 8000", 0, False
WshShell.Run "cmd /c cd /d C:\potato_app && cloudflared.exe tunnel --url http://localhost:8000", 0, False