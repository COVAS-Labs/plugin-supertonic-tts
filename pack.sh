#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

rm -rf dist deps
mkdir -p dist
python -m pip install --target ./deps -r requirements.txt
python scripts/download_supertonic3_models.py

zip -r -9 dist/cn-plugin-supertonic-tts.zip \
    cn-plugin-supertonic-tts.py requirements.txt manifest.json __init__.py deps model/supertonic-3
