"""Download only the three artifacts needed for offline CPU inference."""
import hashlib
import logging
import os
from http.client import HTTPException
from pathlib import Path
from time import sleep
from urllib.request import Request, urlopen

MINILM = "sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
QWEN = "Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main"
FILES = {
    "tokenizer.json": (f"{MINILM}/tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
    "model.onnx": (f"{MINILM}/onnx/model.onnx", "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"),
    "qwen.gguf": (f"{QWEN}/qwen2.5-0.5b-instruct-q4_k_m.gguf", "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"),
}


def download(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    for name, (remote, expected) in FILES.items():
        target = directory / name
        if target.exists():
            with target.open("rb") as existing:
                if hashlib.file_digest(existing, "sha256").hexdigest() == expected:
                    continue
        logging.info("Загрузка %s", name)
        partial = target.with_suffix(".part")
        for attempt in range(4):
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            # Separate cache keys for resumed signed downloads.
            url = f"https://huggingface.co/{remote}?resume={offset}"
            try:
                with urlopen(Request(url, headers=headers), timeout=90) as stream:
                    resumed = stream.status == 206
                    if resumed and not stream.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("Сервер вернул другой диапазон файла")
                    with partial.open("ab" if resumed else "wb") as out:
                        while chunk := stream.read(1024 * 1024):
                            out.write(chunk)
                            if out.tell() > 520_000_000:
                                raise ValueError("Превышен размер модели")
                    length = stream.headers.get("Content-Length")
                    if length and partial.stat().st_size < int(length) + (offset if resumed else 0):
                        raise OSError("Сервер закрыл соединение до конца файла")
                with partial.open("rb") as saved:
                    verified = hashlib.file_digest(saved, "sha256").hexdigest() == expected
                if not verified:
                    partial.unlink()
                    raise OSError(f"Неверная контрольная сумма {name}")
                os.replace(partial, target)
                break
            except (OSError, HTTPException) as exc:
                if getattr(exc, "code", None) == 416:
                    partial.unlink(missing_ok=True)
                if attempt == 3:
                    raise
                logging.warning("Загрузка %s прервана, повтор через %d с", name, 2 ** attempt)
                sleep(2 ** attempt)
