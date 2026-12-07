@echo off
setlocal
pushd "%~dp0" || exit /b 1
python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if not errorlevel 1 (
    python -X utf8 -B -m website --launch %*
    goto finished
)
py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if not errorlevel 1 (
    py -3 -X utf8 -B -m website --launch %*
    goto finished
)
if exist "E:\blender\5.4\python\bin\python.exe" (
    "E:\blender\5.4\python\bin\python.exe" -X utf8 -B -m website --launch %*
    goto finished
)
echo TW_Ragsheid requires Python 3.10 or newer.
popd
pause
exit /b 1

:finished
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%
