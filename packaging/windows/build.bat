@echo off
rem Build the Windows application and its installer from this checkout:
rem   build\windows\dist\pyDRTtools\pyDRTtools.exe
rem   build\windows\pyDRTtools-<version>-Windows-x64-Setup.exe
rem Needs 64-bit Python 3.12 to 3.14 and Inno Setup 6 (https://jrsoftware.org/isdl.php).
rem PYTHON names the interpreter that creates the build environment (default: py -3.12), a python.org Python.

setlocal
cd /d "%~dp0..\.."
if not defined PYTHON set "PYTHON=py -3.12"
set "OUT=build\windows"
set "VENV=%OUT%\venv"
set "PY=%VENV%\Scripts\python.exe"
set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"
rem Inno Setup installed without administrator rights ("for me only") goes here.
if not exist "%ISCC%" set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" (
    echo ERROR: Inno Setup 6 was not found; install it from https://jrsoftware.org/isdl.php
    goto :error
)
rem PyInstaller does not collect the ffi DLL of a conda Python (in its Library\bin): an application built from one
rem stops at start with "DLL load failed while importing _ctypes".
%PYTHON% -c "import os, sys; sys.exit(3 if os.path.isdir(os.path.join(sys.base_prefix, 'conda-meta')) else 0)"
if "%ERRORLEVEL%"=="3" (
    echo ERROR: %PYTHON% is a conda Python, and an application built from it cannot start. Set PYTHON to a python.org Python, such as py -3.12.
    goto :error
)

echo [1/5] Build environment in %VENV%
if not exist "%PY%" %PYTHON% -m venv "%VENV%" || goto :error

echo [2/5] pyDRTtools with its GUI, and PyInstaller
"%PY%" -m pip install --upgrade pip || goto :error
"%PY%" -m pip install ".[gui]" "pyinstaller>=6.10" || goto :error
rem pip keeps an installed pyDRTtools of the same version; this checkout must replace it.
"%PY%" -m pip install --force-reinstall --no-deps . || goto :error
"%PY%" -c "import pyDRTtools; print(pyDRTtools.__version__)" > "%OUT%\version.txt" || goto :error
set /p VERSION=<"%OUT%\version.txt"

echo [3/5] Application pyDRTtools %VERSION%
"%PY%" -m PyInstaller --noconfirm --clean --distpath "%OUT%\dist" --workpath "%OUT%\work" ^
    "packaging\windows\pyDRTtools.spec" || goto :error

echo [4/5] Self-test of the application
del "%OUT%\self-test.log" 2>nul
rem At most 600 s: an application that cannot start waits on an error dialog, and the time limit stops it.
"%PY%" -c "import subprocess, sys; sys.exit(subprocess.run(sys.argv[1:], timeout=600).returncode)" ^
    "%OUT%\dist\pyDRTtools\pyDRTtools.exe" --self-test "%CD%\%OUT%\self-test.log"
rem "if errorlevel 1" misses a crash: its exit code is a negative NTSTATUS; the log must also say ok.
set "SELF_TEST=%ERRORLEVEL%"
findstr /x /c:"ok" "%OUT%\self-test.log" >nul 2>nul || set "SELF_TEST=failed"
if not "%SELF_TEST%"=="0" (
    echo Self-test exit code: %SELF_TEST%
    type "%OUT%\self-test.log" 2>nul
    goto :error
)

echo [5/5] Installer
"%ISCC%" /Qp "/DMyAppVersion=%VERSION%" "/DBuildDir=%CD%\%OUT%" "packaging\windows\pyDRTtools.iss" || goto :error

echo.
echo Built %OUT%\pyDRTtools-%VERSION%-Windows-x64-Setup.exe
if not defined CI pause
exit /b 0

:error
echo.
echo The Windows build failed.
if not defined CI pause
exit /b 1
