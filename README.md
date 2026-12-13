# 😊 Duygu Analizi

Kamera görüntüsündeki veya yüklenen fotoğraftaki yüzleri bulan, her yüz için **duygu durumunu (7 duygu)** ve **yaş grubunu** tahmin eden ve sonuçları raporlayan bir görüntü işleme projesi.

Yönetim Bilişim Sistemleri 4. sınıf — Görüntü İşleme dersi final projesi.

## Örnek kullanım alanları

Sistem genel amaçlıdır; sonuçları anonim olarak raporladığı için farklı alanlarda karar desteği sağlayabilir:

- **Mağaza:** Müşterilerin yaş grubu ve memnuniyet durumu, saatlere göre yoğunluk
- **Eğitim:** Ders sırasında sınıfın genel duygu durumu
- **Reklam / ürün testi:** İzleyicilerin içeriğe verdiği duygusal tepki

## Özellikler

- Fotoğraf yükleme, anlık çekim ve canlı kamera ile analiz
- YuNet (derin öğrenme) ve Haar Cascade (klasik) yüz tespiti
- Göz hizasına göre yüz hizalama
- Ön İşleme Laboratuvarı: tespit → hizalama → gri ton → histogram eşitleme → model girdisi adımları
- Raporlar: duygu ve yaş dağılımı, yaş × duygu ısı haritası, CSV çıktısı
- Gizlilik: fotoğraflar kaydedilmez, yalnızca anonim etiketler tutulur

## Kullanılan teknolojiler

Python, OpenCV, TensorFlow / Keras, Streamlit, NumPy, Pandas, Altair, scikit-learn, Google Colab

## Kurulum ve çalıştırma

```bash
conda activate my_env_1          # veya kendi Python ortamınız
pip install -r requirements.txt
streamlit run app.py
```

> Not: OpenCV 4.x gereklidir (`pip install "opencv-python<5"`).

## Dosya yapısı

| Dosya | Açıklama |
| --- | --- |
| `app.py` | Streamlit uygulaması |
| `model_egitimi.ipynb` | v1 model eğitimi (sıfırdan CNN, FER2013 + UTKFace) |
| `model_egitimi_v2.ipynb` | v2 model eğitimi (MobileNetV2 transfer learning, FER2013 + AffectNet, FairFace + UTKFace) |
| `*.h5`, `*_v2_agirliklar.npz` | Eğitilmiş model ağırlıkları |
| `*_v2_bilgi.json` | v2 modellerinin sınıf ve başarı bilgileri |
| `*.png` | Eğitim grafikleri ve confusion matrix'ler |
