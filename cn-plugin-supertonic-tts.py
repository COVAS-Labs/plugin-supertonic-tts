
"""
Supertonic TTS Plugin for COVAS:NEXT
Provides offline Text-to-Speech capabilities using the Supertonic 3 model.
"""

from pathlib import Path
from typing import override, Iterable, Any
import os
import re
import threading
import numpy as np
import samplerate

from supertonic import Style, TTS
from supertonic.config import (
    DEFAULT_MAX_CHUNK_LENGTH,
    DEFAULT_MAX_CHUNK_LENGTH_KO,
    DEFAULT_SILENCE_DURATION,
    MAX_SPEED,
    MIN_SPEED,
    SUPPORTED_LANGUAGES,
)
from supertonic.utils import chunk_text

from lib.PluginHelper import TTSModel
from lib.PluginSettingDefinitions import (
    PluginSettings,
    ModelProviderDefinition,
    SettingsGrid,
    ParagraphSetting,
    SelectSetting,
    NumericalSetting,
)
from lib.PluginBase import PluginBase, PluginManifest
from lib.Logger import log

DEFAULT_ONNX_THREADS = min(4, max(1, (os.cpu_count() or 1) // 2))
SETTINGS_SCHEMA_VERSION = 1
MODEL_NAME = "supertonic-3"
OUTPUT_RATE = 24_000
DEFAULT_QUALITY_STEPS = 8
MAX_QUALITY_STEPS = 12
VOICES = {
    "M1": "Alex", "M2": "James", "M3": "Robert", "M4": "Sam", "M5": "Daniel",
    "F1": "Sarah", "F2": "Lily", "F3": "Jessica", "F4": "Olivia", "F5": "Emily",
}


def _migrate_settings(settings: dict[str, Any], from_version: int) -> None:
    if from_version == 0:
        try:
            if int(settings.get("onnx_threads", DEFAULT_ONNX_THREADS)) > 4:
                settings["onnx_threads"] = 4
        except (TypeError, ValueError):
            pass


def _apply_pending_migrations(settings: dict[str, Any]) -> None:
    try:
        version = int(settings.get("settings_version", 0))
    except (TypeError, ValueError):
        version = 0

    while version < SETTINGS_SCHEMA_VERSION:
        _migrate_settings(settings, version)
        version += 1
        settings["settings_version"] = version

"""Plugin implementation."""

# --- Plugin Implementation ---

class SupertonicTTSModel(TTSModel):
    """Supertonic Text-to-Speech model implementation."""
    
    def __init__(
        self,
        model_dir: str,
        voice: str = "M1",
        speed: float = 1.05,
        language: str = "en",
        onnx_threads: int = DEFAULT_ONNX_THREADS,
        quality_steps: int = DEFAULT_QUALITY_STEPS,
    ):
        super().__init__("supertonic-tts")
        self.model_dir = model_dir
        self.voice = voice
        self.speed = speed
        self.language = language
        self.onnx_threads = max(1, int(onnx_threads))
        self.quality_steps = min(MAX_QUALITY_STEPS, max(1, quality_steps))
        self._tts_engine: TTS | None = None
        self._voices: dict[str, Style] = {}
        self._model_lock = threading.Lock()
        threading.Thread(target=self._warmup, name="supertonic-tts-warmup", daemon=True).start()

    def _warmup(self) -> None:
        try:
            next(self.synthesize("Привет." if self.language == "ru" else "Hi.", self.voice), None)
            log("info", "Supertonic TTS warmup complete")
        except Exception as exc:
            log("warning", f"Supertonic TTS warmup failed: {exc}")
        
    def _load_models(self):
        with self._model_lock:
            if self._tts_engine is None:
                log("info", f"Loading Supertonic 3 models from {self.model_dir} (CPU)")
                self._tts_engine = TTS(
                    model=MODEL_NAME,
                    model_dir=Path(self.model_dir),
                    auto_download=False,
                    intra_op_num_threads=self.onnx_threads,
                )

    def _get_voice_style(self, voice_name: str) -> Style:
        aliases = {
            "nova": "F1", "alloy": "M1", "echo": "M2",
            "fable": "M1", "onyx": "M2", "shimmer": "F2",
        }
        aliases.update({name.casefold(): code for code, name in VOICES.items()})

        def resolve(name: str) -> str:
            name = (name or "").strip().removesuffix(".json")
            return aliases.get(name.casefold(), name.upper())

        requested = resolve(voice_name)
        preset = requested if requested in VOICES else resolve(self.voice)
        if preset not in VOICES:
            preset = "M1"

        with self._model_lock:
            if preset not in self._voices:
                if self._tts_engine is None:
                    raise RuntimeError("Supertonic TTS engine not initialized")
                self._voices[preset] = self._tts_engine.get_voice_style(preset)
            return self._voices[preset]

    def _normalize_numbers(self, text: str, lang: str) -> str:
        """Convert standalone numeric tokens to localized words when possible.

        Supertonic's character-level model can produce unstable output on raw digits
        in some cases; converting to words improves pronunciation stability.
        """

        try:
            from num2words import num2words  # type: ignore
        except Exception:
            return text

        lang = (lang or "en").strip().lower()
        lang_map = {
            "en": "en",
            "ko": "ko",
            "es": "es",
            "pt": "pt",
            "fr": "fr",
            "ru": "ru",
        }
        target_lang = lang_map.get(lang, lang)

        decimal_comma_langs = {"fr", "es", "pt", "ru"}

        # Match standalone numeric tokens (no adjacent letters/underscore).
        number_pattern = re.compile(r"(?<![\w])([+-]?\d+(?:[\.,]\d+)*)(?![\w])")

        def _parse_number_token(token: str) -> int | float | None:
            raw = token.replace(" ", "")

            if lang == "ru" and raw.count(".") <= 1 and "," not in raw:
                # A dot decimal in game/tool output must not turn 1.5 into 15.
                pass
            elif lang in decimal_comma_langs:
                # Treat ',' as decimal separator; drop '.' thousand separators.
                raw = raw.replace(".", "")
                raw = raw.replace(",", ".")
            else:
                # Treat '.' as decimal separator; drop ',' thousand separators.
                raw = raw.replace(",", "")

            try:
                if "." in raw:
                    return float(raw)
                return int(raw)
            except Exception:
                return None

        def _replace(match: re.Match[str]) -> str:
            token = match.group(1)

            # Skip common date/time patterns like 2026-01-23 or 3:45.
            end = match.end(1)
            start = match.start(1)
            if end < len(text) and text[end] in "-/:" and end + 1 < len(text) and text[end + 1].isdigit():
                return token
            if start > 0 and text[start - 1] in "-/:" and start - 2 >= 0 and text[start - 2].isdigit():
                return token

            value = _parse_number_token(token)
            if value is None:
                return token

            try:
                spoken = num2words(value, lang=target_lang)
            except Exception:
                return token

            spoken = re.sub(r"\s+", " ", str(spoken)).strip()
            return spoken

        return number_pattern.sub(_replace, text)

    @override
    def synthesize(self, text: str, voice: str) -> Iterable[bytes]:
        if not text.strip():
            return

        self._load_models()
        engine = self._tts_engine
        if engine is None:
            raise RuntimeError("Supertonic TTS engine not initialized")

        lang = (self.language or "en").strip().lower()
        if lang not in SUPPORTED_LANGUAGES:
            log("warning", f"Unsupported language '{lang}', falling back to 'en'")
            lang = "en"

        style = self._get_voice_style(voice or self.voice)
        max_length = DEFAULT_MAX_CHUNK_LENGTH_KO if lang == "ko" else DEFAULT_MAX_CHUNK_LENGTH
        speed = min(MAX_SPEED, max(MIN_SPEED, self.speed))
        text = self._normalize_numbers(text, lang)
        for index, text_chunk in enumerate(chunk_text(text, max_length)):
            audio, duration = engine.synthesize(
                text_chunk, style, total_steps=self.quality_steps, speed=speed, lang=lang,
            )
            samples = audio[0, :round(duration[0].item() * engine.sample_rate)]
            if engine.sample_rate != OUTPUT_RATE:
                samples = samplerate.resample(samples, OUTPUT_RATE / engine.sample_rate, "sinc_fastest")
            pcm = np.clip(np.rint(samples * 32768), -32768, 32767).astype("<i2").tobytes()

            if index:
                yield bytes(round(DEFAULT_SILENCE_DURATION * OUTPUT_RATE) * 2)
            for offset in range(0, len(pcm), 1024):
                yield pcm[offset:offset + 1024]


class SupertonicPlugin(PluginBase):
    """
    Plugin providing Supertonic Text-to-Speech services.
    """

    settings_schema_version = SETTINGS_SCHEMA_VERSION
    
    def __init__(self, plugin_manifest: PluginManifest):
        super().__init__(plugin_manifest)

        voice_select_options = self._build_voice_select_options()
        language_select_options = self._build_language_select_options()
        
        self.settings_config = PluginSettings(
            key="Supertonic TTS",
            label="Supertonic TTS",
            icon="volume_up",
            grids=[
                SettingsGrid(
                    key="general",
                    label="General",
                    fields=[
                        ParagraphSetting(
                            key="info_text",
                            label=None,
                            type="paragraph",
                            readonly=False,
                            placeholder=None,
                            
                            content='To use Supertonic TTS, select it as your "TTS provider" in "Advanced" → "TTS Settings".'
                        ),
                    ]
                ),
            ]
        )
        
        
        self.model_providers = [
            ModelProviderDefinition(
                kind='tts',
                id='supertonic-tts',
                label='Supertonic 3 (Local)',
                settings_config=[
                    SettingsGrid(
                        key='settings',
                        label='Settings',
                        fields=[
                            SelectSetting(
                                key='voice',
                                label='Voice style',
                                type='select',
                                readonly=False,
                                placeholder=None,
                                default_value='M1',
                                select_options=voice_select_options,
                                multi_select=False,
                            ),
                            SelectSetting(
                                key='language',
                                label='Language',
                                type='select',
                                readonly=False,
                                placeholder=None,
                                default_value='en',
                                select_options=language_select_options,
                                multi_select=False,
                            ),
                            NumericalSetting(
                                key='onnx_threads',
                                label='CPU Threads',
                                type='number',
                                readonly=False,
                                placeholder=str(DEFAULT_ONNX_THREADS),
                                default_value=DEFAULT_ONNX_THREADS,
                                min_value=1,
                                max_value=max(1, os.cpu_count() or 1),
                                step=1,
                            ),
                            NumericalSetting(
                                key='quality_steps',
                                label='Quality Steps',
                                type='number',
                                readonly=False,
                                placeholder=str(DEFAULT_QUALITY_STEPS),
                                default_value=DEFAULT_QUALITY_STEPS,
                                min_value=1,
                                max_value=MAX_QUALITY_STEPS,
                                step=1,
                            ),
                            NumericalSetting(
                                key='speed',
                                label='Speed',
                                type='number',
                                readonly=False,
                                placeholder='1.05',
                                default_value=1.05,
                                min_value=0.8,
                                max_value=1.8,
                                step=0.1,
                            ),
                        ]
                    )
                ]
            )
        ]

    @override
    def migrate_settings(self, settings: dict[str, Any], from_version: int) -> None:
        _migrate_settings(settings, from_version)

    def _build_language_select_options(self) -> list[dict[str, object]]:
        # SelectOption: { key, label, value, disabled }
        labels = {
            "en": "English (en)",
            "ko": "Korean (ko)",
            "es": "Spanish (es)",
            "pt": "Portuguese (pt)",
            "fr": "French (fr)",
            "ru": "Russian (ru)",
        }
        options: list[dict[str, object]] = []
        for lang in SUPPORTED_LANGUAGES:
            options.append(
                {
                    "key": lang,
                    "label": labels.get(lang, lang),
                    "value": lang,
                    "disabled": False,
                }
            )
        return options

    def _build_voice_select_options(self) -> list[dict[str, object]]:
        return [
            {"key": code, "label": f"{name} ({code})", "value": code, "disabled": False}
            for code, name in VOICES.items()
        ]

    @override
    def create_model(self, provider_id: str, settings: dict[str, Any]) -> TTSModel:
        """Create a model instance for the given provider."""
        
        if provider_id == 'supertonic-tts':
            _apply_pending_migrations(settings)
            plugin_dir = os.path.dirname(os.path.abspath(__file__))
            model_dir = os.path.join(plugin_dir, "model", MODEL_NAME)
            
            voice = settings.get('voice', 'M1')
            language = settings.get('language', 'en')
            speed = float(settings.get('speed', 1.05))
            onnx_threads = int(settings.get('onnx_threads', DEFAULT_ONNX_THREADS))
            
            saved_quality_steps = settings.get('quality_steps')
            quality_steps = DEFAULT_QUALITY_STEPS if saved_quality_steps is None else int(saved_quality_steps)
            return SupertonicTTSModel(
                model_dir=model_dir,
                voice=voice,
                speed=speed,
                language=language,
                onnx_threads=onnx_threads,
                quality_steps=quality_steps,
            )
            
        raise ValueError(f'Unknown Supertonic provider: {provider_id}')

if __name__ == "__main__":
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "deps")
    plugin_manifest = PluginManifest(
        name="Supertonic TTS Plugin",
        version="0.2.0",
        author="COVAS:NEXT",
        description="Supertonic TTS Plugin for COVAS:NEXT"
    )
    plugin = SupertonicPlugin(plugin_manifest)
    try:
        model = plugin.create_model('supertonic-tts', {})
        log('info', "Supertonic TTS Plugin initialized successfully.")
    except Exception as e:
        log('error', f"Failed to initialize plugin: {e}")
