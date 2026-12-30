"""Geri birlestirilen YOLOv8n modelini bir gorselde dener (GPU gerekmez).

Kullanim:
  python test.py               paketle gelen ornek gorsel
  python test.py gorsel.jpg    kendi gorselin

Once kurulum:  pip install ultralytics
"""
import sys
from pathlib import Path

MODEL = Path(__file__).resolve().parent / "restored" / "yolov8n.pt"


def main():
    if len(sys.argv) > 2 or sys.argv[1:] in (["-h"], ["--help"]):
        sys.exit(__doc__)
    if not MODEL.is_file():
        sys.exit(f"HATA: model yok: {MODEL}\nOnce calistir: python decode.py parts restored")

    try:
        from ultralytics import YOLO
        from ultralytics.utils import ASSETS
    except ModuleNotFoundError as err:
        sys.exit(f"HATA: '{err.name}' paketi yok. Calistir: python -m pip install ultralytics")

    image = Path(sys.argv[1]) if len(sys.argv) == 2 else ASSETS / "bus.jpg"
    if not image.is_file():
        sys.exit(f"HATA: gorsel bulunamadi: {image}")

    result = YOLO(str(MODEL)).predict(str(image), device="cpu", verbose=False)[0]

    print(f"Gorsel: {image.name}")
    print(f"Sure: {result.speed['inference']:.0f} ms (islemci)")
    print(f"Bulunan nesne: {len(result.boxes)}")
    for cls, conf in zip(result.boxes.cls, result.boxes.conf):
        print(f"  {result.names[int(cls)]:<15} %{float(conf) * 100:.0f}")

    output = Path(f"sonuc_{image.stem}.jpg").resolve()
    result.save(str(output))
    print(f"Kutulu gorsel: {output}")


if __name__ == "__main__":
    main()
