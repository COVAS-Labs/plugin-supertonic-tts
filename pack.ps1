$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    foreach ($path in @("dist", "deps")) {
        if (Test-Path $path) {
            Remove-Item -Recurse -Force $path
        }
    }
    New-Item "dist" -ItemType Directory | Out-Null

    python -m pip install --target ./deps -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "Installing Python dependencies failed." }
    python scripts/download_supertonic3_models.py
    if ($LASTEXITCODE -ne 0) { throw "Downloading Supertonic 3 model files failed." }

    $staging = Join-Path "dist" "stage"
    New-Item (Join-Path $staging "model") -ItemType Directory -Force | Out-Null
    $files = @("cn-plugin-supertonic-tts.py", "requirements.txt", "manifest.json", "__init__.py", "deps")
    Copy-Item -LiteralPath $files -Recurse -Destination $staging
    Copy-Item -LiteralPath "model\supertonic-3" -Recurse -Destination (Join-Path $staging "model")
    Compress-Archive -Path (Join-Path $staging "*") -CompressionLevel Fastest -DestinationPath "dist\cn-plugin-supertonic-ttsPlugin.zip"
    Remove-Item -Recurse -Force $staging
} finally {
    Pop-Location
}
