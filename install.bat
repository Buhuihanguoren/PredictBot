@echo off
rem ============================================================
rem  PredictBot installer (Windows, CUDA)
rem ============================================================
rem  What this script does:
rem    1. Checks Python 3.10+ is installed
rem    2. Creates a local .venv
rem    3. Installs Python dependencies
rem    4. Downloads Camoufox (stealth Firefox for deep-context mode)
rem    5. Downloads llama-server.exe (CUDA build) from llama.cpp
rem    6. Downloads the Qwen3.5-4B GGUF model from Hugging Face
rem    7. Runs a smoke test to verify GPU inference works
rem
rem  Target hardware: any NVIDIA GPU with 4 GB+ VRAM
rem  (Tested on GTX 1660 Ti Mobile, CUDA 13.1)
rem ============================================================

setlocal enabledelayedexpansion
cd /d "%~dp0"

echo.
echo ============================================================
echo  PredictBot installer
echo ============================================================
echo.

rem ---- 1. Python check ----------------------------------------
echo [1/7] Checking Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not on PATH.
    echo        Install Python 3.10 or newer from https://www.python.org/downloads/
    echo        and check "Add python.exe to PATH" during setup.
    pause
    exit /b 1
)
for /f "tokens=2" %%v in ('python --version 2^>^&1') do set PYVER=%%v
echo       Found Python %PYVER%
echo.

rem ---- 2. Virtual environment ---------------------------------
echo [2/7] Creating virtual environment (.venv)...
if exist .venv\Scripts\python.exe (
    echo       .venv already exists, skipping.
) else (
    python -m venv .venv
    if errorlevel 1 (
        echo ERROR: failed to create virtual environment.
        pause
        exit /b 1
    )
    echo       .venv created.
)
echo.

rem ---- 3. Python deps -----------------------------------------
echo [3/7] Installing Python dependencies...
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip --quiet
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: pip install failed.
    pause
    exit /b 1
)
echo       Dependencies installed.
echo.

rem ---- 4. Camoufox stealth browser (optional deep-context mode) ----
echo [4/7] Downloading Camoufox (stealth Firefox, ~530 MB, for deep web context)...
if exist "%LOCALAPPDATA%\camoufox\camoufox\Cache\camoufox.exe" (
    echo       Already present, skipping download.
) else (
    python -m camoufox fetch
    if errorlevel 1 (
        echo WARNING: Camoufox download failed. "Deep context" mode will not work,
        echo          but the fast DDG context mode still does. Re-run:
        echo              python -m camoufox fetch
        echo          any time to enable deep context.
    ) else (
        echo       Camoufox downloaded.
    )
)
rem  Probe: upstream Camoufox has an embedded-manifest bug that declares
rem  'mozglue' as a SxS assembly without registering one. On most Windows
rem  11 boxes this manifests as WinError 14001 / "spawn UNKNOWN" when
rem  Playwright tries to launch the browser. Detect here and warn early;
rem  fast DDG context mode still works without Camoufox.
if exist "%LOCALAPPDATA%\camoufox\camoufox\Cache\camoufox.exe" (
    echo       Testing Camoufox launch...
    "%LOCALAPPDATA%\camoufox\camoufox\Cache\camoufox.exe" --version >nul 2>&1
    if errorlevel 1 (
        echo       WARNING: Camoufox binary fails to launch on this system.
        echo                Likely cause: upstream 'mozglue' SxS-manifest bug.
        echo                Deep context mode will auto-fall-back to DDG snippets.
        echo                Track at https://github.com/daijro/camoufox
    ) else (
        echo       Camoufox launches cleanly.
    )
)
echo.

rem ---- Check curl.exe (ships with Windows 10 build 17063+, April 2018) ----
rem  We use curl.exe instead of PowerShell's Invoke-WebRequest because IWR on
rem  Windows PowerShell 5.1 (default on Win10) buffers the entire download in
rem  RAM before flushing to disk — a 2.8 GB model would OOM an 8 GB machine.
rem  curl.exe streams directly to disk and supports resume (-C -).
where curl.exe >nul 2>&1
if errorlevel 1 (
    echo ERROR: curl.exe not found on PATH.
    echo        PredictBot requires Windows 10 build 17063 or newer
    echo        (curl ships with Windows since April 2018 Update).
    echo        Update Windows, or install curl manually from https://curl.se/windows/
    pause
    exit /b 1
)

rem ---- 5. llama-server.exe (CUDA) -----------------------------
echo [5/7] Downloading llama-server.exe (CUDA build)...
if exist tools\llamacpp\llama-server.exe (
    echo       Already present, skipping.
) else (
    if not exist tools\llamacpp mkdir tools\llamacpp
    set "LLAMA_URL=https://github.com/ggml-org/llama.cpp/releases/latest/download/llama-bin-win-cuda-x64.zip"
    echo       Downloading from !LLAMA_URL!
    rem  -L follow redirects, -C - resume partial download, --fail fail on HTTP 4xx/5xx
    curl.exe -L -C - --fail --retry 3 --retry-delay 2 -o "tools\llamacpp\llamacpp.zip" "!LLAMA_URL!"
    if errorlevel 1 (
        echo ERROR: failed to download llama.cpp release.
        echo        Manually download llama-bin-win-cuda-x64.zip from
        echo        https://github.com/ggml-org/llama.cpp/releases and extract to
        echo        tools\llamacpp\
        pause
        exit /b 1
    )
    echo       Extracting...
    rem  tar.exe (BSD tar) also ships natively on Win10 17063+ and handles .zip.
    rem  If it's missing for any reason, fall back to PowerShell Expand-Archive.
    where tar.exe >nul 2>&1
    if errorlevel 1 (
        powershell -NoProfile -Command ^
            "Expand-Archive -Path 'tools\llamacpp\llamacpp.zip' -DestinationPath 'tools\llamacpp' -Force"
    ) else (
        tar.exe -xf "tools\llamacpp\llamacpp.zip" -C "tools\llamacpp"
    )
    del tools\llamacpp\llamacpp.zip
    if not exist tools\llamacpp\llama-server.exe (
        echo ERROR: llama-server.exe not found after extraction.
        echo        The release layout may have changed. Check tools\llamacpp\
        pause
        exit /b 1
    )
    echo       Done.
)
echo.

rem ---- 6. Qwen3.5-4B GGUF model -------------------------------
echo [6/7] Downloading Qwen3.5-4B UD-Q4_K_XL model (2.8 GB)...
set "MODEL_DIR=models--unsloth--Qwen3.5-4B-GGUF\snapshots\e87f176479d0855a907a41277aca2f8ee7a09523"
set "MODEL_FILE=Qwen3.5-4B-UD-Q4_K_XL.gguf"
if exist "%MODEL_DIR%\%MODEL_FILE%" (
    echo       Already present, skipping.
) else (
    if not exist "%MODEL_DIR%" mkdir "%MODEL_DIR%"
    set "MODEL_URL=https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/%MODEL_FILE%"
    echo       Downloading from !MODEL_URL!
    echo       (this is a 2.8 GB file, expect a few minutes; resume supported if interrupted)
    rem  -C - resumes partial download if the user Ctrl+C's or loses network.
    curl.exe -L -C - --fail --retry 3 --retry-delay 2 -o "%MODEL_DIR%\%MODEL_FILE%" "!MODEL_URL!"
    if errorlevel 1 (
        echo ERROR: failed to download the model.
        echo        If you were interrupted mid-download, just re-run install.bat
        echo        and curl will resume where it left off.
        echo        Or manually download %MODEL_FILE% from
        echo        https://huggingface.co/unsloth/Qwen3.5-4B-GGUF and place it in
        echo        %MODEL_DIR%\
        pause
        exit /b 1
    )
    echo       Done.
)
echo.

rem ---- 7. Smoke test ------------------------------------------
echo [7/7] Running smoke test (loads model, one prediction, no context)...
python -m predictbot predict "Will the sun rise tomorrow?" --no-context --no-reasoning
if errorlevel 1 (
    echo WARNING: smoke test failed. The rest of the install may still work;
    echo          try running:  run.bat
    pause
    exit /b 1
)
echo.

echo ============================================================
echo  Install complete.
echo.
echo  Start the web UI:     run.bat
echo  Ask one question:     python -m predictbot predict "your question"
echo  Interactive CLI:      python -m predictbot predict
echo ============================================================
echo.
pause
