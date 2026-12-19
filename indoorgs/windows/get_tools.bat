@echo off
rem IndoorGS tools download (double-click).
rem Runs: .venv\Scripts\indoorgs.exe get-tools  (the .venv folder next to this windows folder)
rem Downloads the pinned COLMAP 4.2.1 and Brush 0.3.0 builds, checks their SHA256 (docs\TOOLS_PIN.md)
rem and unpacks them into C:\tools, where new_project.bat finds them. Folders already there are kept.
setlocal
for %%I in ("%~dp0..") do set "PKG=%%~fI"
for %%I in ("%~dp0..\..") do set "REPO=%%~fI"
set "IG=%PKG%\.venv\Scripts\indoorgs.exe"
if not exist "%IG%" set "IG=%REPO%\.venv\Scripts\indoorgs.exe"
if not exist "%IG%" goto :no_install

"%IG%" get-tools
if errorlevel 1 goto :fail
echo.
echo Done. Next: new_project.bat finds the tools by itself.
echo A project made before this: in IndoorGS.bat open Menu ^> Build settings ^> Programs,
echo or put the paths printed above under tools: in its project.yaml.
pause
exit /b 0

:no_install
echo [!] IndoorGS is not installed yet. Run install.bat first.
echo     Expected: %IG%
pause
exit /b 1

:fail
echo.
echo [!] get-tools failed. Read the messages above.
pause
exit /b 1
