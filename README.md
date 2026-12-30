# yolov8n-base64

Ultralytics YOLOv8n modelinin (`yolov8n.pt`) base64 metin parçalarına bölünmüş hâli ve onu geri birleştiren küçük bir Python betiği.

## Geri birleştirme

1. `decode.py` dosyasını ve `parts` klasörünü yan yana koy.
2. Çalıştır:

   ```
   python decode.py parts restored
   ```

3. `TAMAM` yazıyorsa model `restored/yolov8n.pt` olarak hazırdır.

Yalnızca Python gerekir, ek paket gerekmez. Parçaların dosya adı ve sırası önemli değildir, ama her parçanın `#B64PART` ile başlayan ilk satırı korunmalıdır. Eksik ya da bozuk parça varsa betik hangisi olduğunu söyler ve dosya yazmaz.

Beklenen SHA256:

```
f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36
```

## Modeli kullanma

```
pip install ultralytics
```

```python
from ultralytics import YOLO

model = YOLO("restored/yolov8n.pt")
model.predict("gorsel.jpg")
```

## Parçaları yeniden oluşturma

```
python encode.py original/yolov8n.pt parts
```

## Kaynak ve lisans

Model [Ultralytics](https://github.com/ultralytics/ultralytics) tarafından geliştirilmiştir ve değiştirilmeden, yalnızca metne çevrilerek paylaşılmıştır. Orijinal dosya: [ultralytics/assets v8.3.0](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt).

Lisans: [AGPL-3.0](LICENSE). Bu repo Ultralytics'in resmî bir projesi değildir.
