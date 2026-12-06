@echo off
rem Build elmodem-drvinst.exe (x64) with Visual Studio 2019+ Build Tools and the Windows 10/11 SDK.
rem Output: packaging\windows\drvinst\out\elmodem-drvinst.exe
setlocal
if defined INCLUDE goto build
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto novs
rem "call" keeps cmd from stripping the quotes around the program path inside for /f.
for /f "usebackq delims=" %%i in (`call "%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
if not defined VS goto novs
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
:build
cd /d "%~dp0"
if not exist out mkdir out
cl.exe /nologo /std:c17 /W4 /O2 /guard:cf /DUNICODE /D_UNICODE /D_WIN32_WINNT=0x0A00 drvinst.c ^
  /Fo:out\ /Fe:out\elmodem-drvinst.exe ^
  /link /DYNAMICBASE /NXCOMPAT /guard:cf crypt32.lib ncrypt.lib setupapi.lib newdev.lib cfgmgr32.lib ^
  wintrust.lib advapi32.lib msports.lib ole32.lib shell32.lib || exit /b 1
echo [build] out\elmodem-drvinst.exe
exit /b 0
:novs
echo [build] no Visual Studio C++ x64 tools found
exit /b 1
