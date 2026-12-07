"""Download the pinned Supertonic 3 model artifacts for the release package."""
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

REVISION = "aafc6e32416a594460b32413efc49d7fe4ce6d46"
BASE_URL = f"https://huggingface.co/supertone-oss-archive/supertonic-3/resolve/{REVISION}"
FILES = (
    "LICENSE",
    "onnx/duration_predictor.onnx",
    "onnx/text_encoder.onnx",
    "onnx/vector_estimator.onnx",
    "onnx/vocoder.onnx",
    "onnx/tts.json",
    "onnx/unicode_indexer.json",
    *(f"voice_styles/{gender}{number}.json" for gender in "MF" for number in range(1, 6)),
)


def download_models(destination: Path) -> None:
    for relative_path in FILES:
        target = destination / relative_path
        if target.is_file() and target.stat().st_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {relative_path}", flush=True)
        with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            partial = Path(handle.name)
        try:
            with urlopen(f"{BASE_URL}/{relative_path}", timeout=120) as response, partial.open("wb") as handle:
                shutil.copyfileobj(response, handle)
            if not partial.stat().st_size:
                raise OSError(f"Empty model file: {relative_path}")
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)


if __name__ == "__main__":
    download_models(Path(__file__).resolve().parent.parent / "model" / "supertonic-3")
