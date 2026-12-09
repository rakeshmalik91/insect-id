@echo off
setlocal enabledelayedexpansion

pushd "%~dp0"

set "MODELS_DIR=models"
set "TARGET_BRANCH=%~1"
if "%TARGET_BRANCH%"=="" set "TARGET_BRANCH=main"

if not exist "%MODELS_DIR%" (
    echo ERROR: Models directory not found at "%MODELS_DIR%"
    popd
    exit /b 1
)

set /a FILE_COUNT=0
for %%F in ("%MODELS_DIR%\*.zip" "%MODELS_DIR%\*.pt") do (
    set /a FILE_COUNT+=1
)
if %FILE_COUNT% EQU 0 (
    echo ERROR: No .zip or .pt files found in "%MODELS_DIR%"
    popd
    exit /b 1
)

for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyy.MM.dd"') do set "TODAY=%%i"
set "RELEASE_NAME=models"

echo Removing older model releases from origin...
for /f "delims=" %%R in ('gh release list --limit 100 --json tagName --jq ".[].tagName | select(. == \"models\" or startswith(\"models-\"))"') do (
    echo Deleting release and tag: %%R
    gh release delete "%%R" --yes --cleanup-tag
    if errorlevel 1 (
        echo WARNING: Failed to delete release "%%R".
    )
)

echo Creating GitHub release "%RELEASE_NAME%" on branch "%TARGET_BRANCH%"...
REM GitHub Releases require a tag; --target creates the tag on the target branch
gh release create "%RELEASE_NAME%" --target "%TARGET_BRANCH%" --title "%RELEASE_NAME%" --notes "Models release %TODAY%" --latest=false
if errorlevel 1 (
    echo ERROR: Failed to create release "%RELEASE_NAME%".
    popd
    exit /b 1
)

echo Uploading %FILE_COUNT% model files separately to "%RELEASE_NAME%"...
for %%F in ("%MODELS_DIR%\*.zip" "%MODELS_DIR%\*.pt") do (
    echo Uploading "%%~nxF"...
    gh release upload "%RELEASE_NAME%" "%%F" --clobber
    if errorlevel 1 (
        echo ERROR: Failed to upload "%%~nxF".
        popd
        exit /b 1
    )
)

echo Successfully created release "%RELEASE_NAME%" with %FILE_COUNT% model files.
popd
endlocal
