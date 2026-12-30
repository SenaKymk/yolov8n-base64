"""Bir dosyayi base64 metin parcalarina boler.

Kullanim:  python encode.py original/yolov8n.pt parts
"""
import base64
import hashlib
import sys
from pathlib import Path

PART_CHARS = 500_000   # parca basina base64 karakteri
LINE_CHARS = 200       # satir uzunlugu (yalnizca okunabilirlik icin)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    data = src.read_bytes()
    file_sha = hashlib.sha256(data).hexdigest()
    text = base64.b64encode(data).decode("ascii")
    chunks = [text[i:i + PART_CHARS] for i in range(0, len(text), PART_CHARS)]

    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("part_*.txt")):
        sys.exit(f"HATA: {out} icinde eski parcalar var, once onlari kaldir.")

    total = len(chunks)
    for n, chunk in enumerate(chunks, 1):
        part_sha = hashlib.sha256(chunk.encode("ascii")).hexdigest()
        header = f"#B64PART {n}/{total} name={src.name} part={part_sha} file={file_sha}"
        lines = [chunk[i:i + LINE_CHARS] for i in range(0, len(chunk), LINE_CHARS)]
        body = "\n".join([header, *lines]) + "\n"
        (out / f"part_{n:02d}.txt").write_text(body, encoding="ascii", newline="\n")

    print(f"{src.name}: {len(data):,} bayt -> {len(text):,} karakter, {total} parca")
    print(f"SHA256: {file_sha}")


if __name__ == "__main__":
    main()
