@echo off
rem NIB의 눈 — SearXNG 검색 엔진 시작 (포트 8888, 로컬 전용)
cd /d %~dp0searxng
set SEARXNG_SETTINGS_PATH=%~dp0searxng\settings_local.yml
start "searxng" /min venv\Scripts\python.exe -m searx.webapp
echo SearXNG starting on http://127.0.0.1:8888
