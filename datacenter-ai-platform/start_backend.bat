@echo off
REM ── AetherDC Backend Launcher ──────────────────────────────────────────────
cd /d %~dp0backend
if not exist .env (
    copy .env.example .env >nul 2>&1
)
echo Starting AetherDC FastAPI backend on http://127.0.0.1:8000 ...
echo (Loading 3 AI agents — this takes ~10-25s on first run)
echo.
.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
