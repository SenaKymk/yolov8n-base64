"""Base64 parcalarini birlestirip orijinal dosyayi geri olusturur.

Kullanim:  python decode.py parts restored

Yalnizca Python'un kendisi yeterli, ek paket gerekmez. Parcalarin dosya adi ve
sirasi onemli degil: sira her parcanin ilk satirindan okunur. Satir sonu ve
bosluk farklari yok sayilir. Eksik ya da bozuk parca varsa hangisi oldugunu
soyler ve dosya yazmaz.
"""
import base64
import hashlib
import re
import sys
from pathlib import Path

HEADER = re.compile(
    r"#B64PART (\d+)/(\d+) name=(.+?) part=([0-9a-f]{64}) file=([0-9a-f]{64})"
)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    parts, problems, metas = {}, [], set()

    for path in sorted(src.glob("*.txt")):
        # Not Defteri dosyanin basina BOM ekleyebilir, utf-8-sig bunu temizler.
        text = path.read_text(encoding="utf-8-sig", errors="replace").lstrip()
        first, _, body = text.partition("\n")
        match = HEADER.fullmatch(first.strip())
        if not match:
            problems.append(f"{path.name}: ilk satir (#B64PART ...) eksik veya bozuk")
            continue
        n, total, name, part_sha, file_sha = match.groups()
        chunk = "".join(body.split())
        if hashlib.sha256(chunk.encode("utf-8")).hexdigest() != part_sha:
            problems.append(f"{path.name}: parca {n} bozuk, yeniden kopyala")
            continue
        metas.add((int(total), name, file_sha))
        parts[int(n)] = chunk

    if len(metas) > 1:
        problems.append("Klasorde farkli dosyalara ait parcalar karismis")
    elif metas:
        total = next(iter(metas))[0]
        missing = [n for n in range(1, total + 1) if n not in parts]
        if missing:
            problems.append(f"Gecerli kopyasi olmayan parcalar: {missing}")
    elif not problems:
        problems.append(f"{src} icinde .txt parca bulunamadi")

    if problems:
        sys.exit("HATA:\n  " + "\n  ".join(problems))

    total, name, file_sha = metas.pop()
    data = base64.b64decode("".join(parts[n] for n in range(1, total + 1)), validate=True)
    if hashlib.sha256(data).hexdigest() != file_sha:
        sys.exit("HATA: birlesen dosyanin SHA256 degeri tutmuyor")

    out.mkdir(parents=True, exist_ok=True)
    target = out / Path(name).name
    target.write_bytes(data)
    print(f"TAMAM: {target} ({len(data):,} bayt)")
    print(f"SHA256: {file_sha}")


if __name__ == "__main__":
    main()
