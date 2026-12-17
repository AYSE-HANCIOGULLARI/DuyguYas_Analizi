# Duygu Analizi: Mağaza Müşteri Analizi

Müşterinin yüzündeki ifade, alışveriş yapıp yapmayacağını ne kadar etkiliyor?

Bu proje kamera görüntüsündeki ya da fotoğraftaki yüzleri bulur, her yüz için **duygu durumunu (7 duygu)** ve **yaş grubunu (6 grup)** tahmin eder. Sonuçlar satış verisiyle birleştirildiğinde mağaza hangi saatte, hangi müşteri grubunu kaybettiğini görür ve ne yapması gerektiğine dair öneriler alır.

Yönetim Bilişim Sistemleri 4. sınıf, Görüntü İşleme dersi final projesi.

## Sonuçlar

Modeller üç aşamada geliştirildi. v2 ve v3 aynı veri ve aynı test kümesiyle ölçüldü.

| Sürüm | Yöntem | Duygu doğruluğu | Yaş doğruluğu | Yaş (en fazla 1 grup hata) |
| --- | --- | --- | --- | --- |
| v1 | Sıfırdan CNN, 48×48 gri, FER2013 + UTKFace | %60 | %58 (5 grup) | – |
| v2 | MobileNetV2 transfer learning, 96×96, 4 veri seti | %63,4 | %58,7 (6 grup) | %93,9 |
| v3 | v2 + label smoothing, AdamW, random erasing | **%65,1** | **%60,5** | **%95,1** |

Uygulama v3 modellerini kullanır. Tahmin anında yüz ve aynalanmış hali birlikte değerlendirildiğinde duygu doğruluğu %65,9'a çıkar.

## Veri setleri

| Görev | Veri seti | Boyut |
| --- | --- | --- |
| Duygu | FER2013 | ~35 bin yüz |
| Duygu | AffectNet (alt küme) | ~29 bin yüz |
| Yaş | FairFace | ~97 bin yüz |
| Yaş | UTKFace | ~23 bin yüz |

Veri setleri depoya konmadı; eğitim defterleri onları Colab'da otomatik indirir.

## Özellikler

- **Yönetici girişi:** uygulama kullanıcı adı ve şifreyle açılır. İlk açılışta yönetici hesabı oluşturulur; şifre açık yazılmaz, PBKDF2 ile tuzlanmış özeti `yonetici.json` dosyasında tutulur (bu dosya GitHub'a yüklenmez). Çıkış yapınca oturumdaki bütün kayıtlar silinir.
- **Fotoğraf yükleme, anlık çekim ve canlı kamera** ile analiz; her analizde yapılan adımlar ve süreleri gösterilir
- **YuNet** (derin öğrenme) ve **Haar Cascade** (klasik) yüz tespiti, 5 yüz noktası ve göz hizasına göre hizalama
- **Ön işleme laboratuvarı:** bir yüzün tespit → hizalama → kırpma → gri ton → histogram eşitleme → model girdisi aşamaları, histogram grafiği ve klasik filtreler (Canny, Sobel, Laplace, Otsu)
- **Mağaza raporu:** duyguya, yaşa ve saate göre satın alma oranı; verinin kendisinden üretilen bulgular ve "mağaza ne yapmalı" önerileri; indirilebilir rapor
- **Kasa fişleriyle saatlik eşleştirme:** kişileri tanımadan, yalnızca saatlik toplamlarla gerginlik ve satış ilişkisi
- **Model bilgisi:** eğitim grafikleri, karışıklık matrisleri ve sürümlerin karşılaştırması

## Gizlilik

Fotoğraf ve video saklanmaz, kimse tanınmaz ve kişiler kasa fişleriyle eşleştirilmez. Yalnızca "14:05, Mutlu, 20-29 yaş" gibi anonim etiketler tutulur. Gerçek bir mağazada kullanılmadan önce KVKK kapsamında aydınlatma ve hukuki değerlendirme gerekir.

Mağaza raporundaki **örnek mağaza günü bir simülasyondur**: satın alma oranları varsayımlarla üretilmiştir ve gerçek satış verisi değildir. Gerçek kullanımda satın alma bilgisi kasa sisteminden gelir.

## Kullanılan teknolojiler

Python, OpenCV (YuNet, Haar Cascade, görüntü işleme), TensorFlow / Keras (CNN, MobileNetV2), Streamlit (arayüz), NumPy, Pandas, Altair (grafikler), scikit-learn (değerlendirme), Google Colab (T4 GPU ile eğitim)

## Kurulum ve çalıştırma

```bash
conda activate my_env_1          # ya da kendi Python ortamınız
pip install -r requirements.txt
streamlit run app.py
```

Uygulama ilk açılışta YuNet modelini (~230 KB) otomatik indirir ve duygu-yaş modellerini arka planda yükler.

## Dosyalar

| Dosya | Açıklama |
| --- | --- |
| `app.py` | Streamlit uygulaması |
| `model_egitimi.ipynb` | v1 eğitimi: sıfırdan CNN |
| `model_egitimi_v2.ipynb` | v2 eğitimi: MobileNetV2 transfer learning (çıktılarıyla) |
| `model_egitimi_v3.ipynb` | v3 eğitimi: daha güçlü düzenlileştirme (çıktılarıyla) |
| `*.h5` | v1 model ağırlıkları |
| `*_v2_agirliklar.npz`, `*_v3_agirliklar.npz` | v2 ve v3 model ağırlıkları |
| `*_bilgi.json` | Modellerin sınıfları ve test başarıları |
| `*.png` | Eğitim grafikleri, karışıklık matrisleri, veri örnekleri |
| `face_detection_yunet_2023mar.onnx` | YuNet yüz tespit modeli |
| `.streamlit/config.toml` | Arayüz renk teması (krem ve bordo) |
