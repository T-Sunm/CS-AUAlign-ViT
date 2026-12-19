"""Class mapping and input artifact identity."""
import hashlib
from pathlib import Path

CLASSES = ("anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise")

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
