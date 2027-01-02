"""Fetch and check the three files needed by the SmolLM2 experiment."""

from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

MODEL = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DIRECTORY = Path("models/smollm2-135m")
FILES = {
    "config.json": "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "model.safetensors": "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
}


def verify(path, expected):
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(2**20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"unexpected SHA-256 for {path.name}")


def check_files(*, download=False):
    for name, expected in FILES.items():
        path = DIRECTORY / name
        if path.exists():
            verify(path, expected)
            continue
        if not download:
            raise FileNotFoundError(f"{name} missing. Run python -m inference.model")
        DIRECTORY.mkdir(exist_ok=True, parents=True)
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
        with NamedTemporaryFile(dir=DIRECTORY, delete=False) as temp:
            part = Path(temp.name)
            try:
                with urlopen(url, timeout=120) as response:
                    shutil.copyfileobj(response, temp)
                temp.close()
                verify(part, expected)
                part.replace(path)
            finally:
                part.unlink(missing_ok=True)


if __name__ == "__main__":
    check_files(download=True)
    print(f"Verified {MODEL} at {REVISION}")
