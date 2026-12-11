@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul 2>&1
cd /d %~dp0
python nib01\bench_compile.py > nib01\bench2.log 2>&1
