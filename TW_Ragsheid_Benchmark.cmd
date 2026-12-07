@echo off
setlocal
pushd "%~dp0" || exit /b 1

set "suite="
if not "%~1"=="" goto select_python
echo 1. Chinese dates - 16 cases
echo 2. Paper IRS evaluation - 430 cases
echo 3. Paper adaptive evaluation - 139 cases
choice /c 123 /n /m "Choose a benchmark [1/2/3]: "
if "%errorlevel%"=="1" set "suite=chinese"
if "%errorlevel%"=="2" set "suite=irs"
if "%errorlevel%"=="3" set "suite=adaptive"
if not defined suite (
    popd
    exit /b 1
)

:select_python
rem Prefer the author's environment for an English benchmark.
if "%suite%"=="irs" goto try_author
if "%suite%"=="adaptive" goto try_author
if /i "%~1"=="irs" goto try_author
if /i "%~1"=="adaptive" goto try_author
goto try_python

:try_author
"E:\RagShield_Code\.venv\Scripts\python.exe" -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if errorlevel 1 goto try_python
"E:\RagShield_Code\.venv\Scripts\python.exe" -X utf8 -B benchmark.py %suite% %*
goto finished

:try_python
python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if not errorlevel 1 (
    python -X utf8 -B benchmark.py %suite% %*
    goto finished
)
py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if not errorlevel 1 (
    py -3 -X utf8 -B benchmark.py %suite% %*
    goto finished
)
if exist "E:\blender\5.4\python\bin\python.exe" (
    "E:\blender\5.4\python\bin\python.exe" -X utf8 -B benchmark.py %suite% %*
    goto finished
)
echo TW_Ragsheid requires Python 3.10 or newer.
popd
pause
exit /b 1

:finished
set "result=%errorlevel%"
popd
if "%~1"=="" pause
if not "%result%"=="0" if not "%~1"=="" pause
exit /b %result%
