@echo off
REM ── AetherDC Frontend Launcher ─────────────────────────────────────────────
cd /d %~dp0frontend
echo Starting AetherDC React frontend on http://localhost:5173 ...
npm run dev
