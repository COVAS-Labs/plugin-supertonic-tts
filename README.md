# COVAS:NEXT Plugin Supertonic TTS

Run TTS locally using Supertone Supertonic TTS models via ONNX Runtime.

## About

This plugin provides offline Text-to-Speech (TTS) capabilities for COVAS:NEXT using the **Supertonic 3** model. This allows for high-quality, **ultra low-latency** speech synthesis **even on slow systems**, without requiring an internet connection.

Supertonic 3 supports 31 languages, including Russian (`ru`) and English (`en`). Select **Olivia (F4)** in **Voice style** and choose the language in the provider settings.

### Voice Support
The included model supports multiple voices:
- **M1–M5**: Male voices
- **F1–F5**: Female voices

## Features

- **Offline Synthesis**: No internet connection required.
- **High Quality**: Uses Supertone's Supertonic architecture.
- **Efficient**: Runs on CPU using ONNX Runtime.
- **Quality Steps**: Set the number of synthesis steps in the provider settings (1–12, default 8). Lower values generate audio faster.
- **Number Handling**: Converts digits to spoken words (localized to the selected language) to avoid unstable pronunciation on raw numeric tokens.

## Installation

Download the latest release under the *Releases* section on the right. Follow the instructions on [COVAS:NEXT Plugins](https://ratherrude.github.io/Elite-Dangerous-AI-Integration/plugins/) to install the plugin.

Unpack the plugin into the `plugins` folder in the COVAS:NEXT AppData folder, leading to the following folder structure:
* `plugins`
    * `cn-plugin-supertonic-tts`
        * `cn-plugin-supertonic-tts.py`
        * `requirements.txt`
        * `deps`
        * `model`
        * `__init__.py`
        * etc.
    * `OtherPlugin`

# Development
During development, clone the COVAS:NEXT repository and place your plugin-project in the plugins folder.  
Install the dependencies to your local .venv virtual environment using `pip`, by running this command in the `cn-plugin-supertonic-tts` folder:
```bash
  pip install -r requirements.txt
```

Follow the [COVAS:NEXT Plugin Development Guide](https://ratherrude.github.io/Elite-Dangerous-AI-Integration/plugins/Development/) for more information on developing plugins.

## Packaging
Use the `./pack.ps1` or `./pack.sh` scripts to package the plugin and any Python dependencies in the `deps` folder.

The pack scripts download the pinned Supertonic 3 artifacts into `model/supertonic-3/` (about 400 MB) and include the model's BigScience Open RAIL-M license. You can also prefetch them with `python scripts/download_supertonic3_models.py`. Each package contains the same `onnx/` and `voice_styles/` layout required by the upstream Supertonic Python package.

The provider ID and settings keys are unchanged. Upgrading the plugin keeps the selected voice code, language, playback speed, and CPU thread setting. Version 2 model files are not used by Supertonic 3.

## Releasing
This project includes a GitHub Actions workflow that automatically creates releases. To create a new release:

1. Tag your commit with a version number:
   ```bash
   git tag v1.0.0
   ```
2. Push the tag to GitHub:
   ```bash
   git push origin v1.0.0
   ```

The workflow will automatically build the plugin using the pack script and create a GitHub Release with the zip file attached.
    
## Acknowledgements

 - [COVAS:NEXT](https://github.com/RatherRude/Elite-Dangerous-AI-Integration)
 - [Supertonic](https://huggingface.co/supertone-oss-archive/supertonic-3) - For the TTS model.
 - [ONNX Runtime](https://onnxruntime.ai/) - For the underlying inference engine.
