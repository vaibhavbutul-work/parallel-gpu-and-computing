@echo off
rem Builds embedding_bag.exe. Works from a normal cmd window: it finds Visual Studio itself.
cd /d "%~dp0.."
where cl >nul 2>nul && goto build
for %%V in (18 2022) do for %%E in (BuildTools Community Professional Enterprise) do for %%P in ("%ProgramFiles(x86)%" "%ProgramFiles%") do (
  if exist "%%~P\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat" (
    call "%%~P\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
    goto build
  )
)
echo Could not find Visual Studio C++ tools.
exit /b 1
:build
nvcc -O3 -std=c++17 -arch=sm_89 src\embedding_bag.cu -o embedding_bag.exe
exit /b %errorlevel%
