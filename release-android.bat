@echo off
setlocal enabledelayedexpansion

pushd "%~dp0"

set "APK_PATH=insect-id-app\app\build\outputs\apk\release\app-release.apk"
set "TARGET_BRANCH=%~1"
if "%TARGET_BRANCH%"=="" set "TARGET_BRANCH=main"

if not exist "%APK_PATH%" (
    echo ERROR: APK not found at "%APK_PATH%"
    popd
    exit /b 1
)

for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyy.MM.dd"') do set "TODAY=%%i"
set "RELEASE_NAME=android-%TODAY%"

echo Creating GitHub release "%RELEASE_NAME%" on branch "%TARGET_BRANCH%"...
gh release create "%RELEASE_NAME%" "%APK_PATH%" --target "%TARGET_BRANCH%" --title "%RELEASE_NAME%" --notes "Android release %TODAY%"
if errorlevel 1 (
    echo ERROR: Failed to create release "%RELEASE_NAME%".
    popd
    exit /b 1
)

echo Successfully created release "%RELEASE_NAME%".
popd
endlocal
