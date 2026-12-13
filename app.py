import json
import math
import os
import time
import urllib.request
from datetime import datetime

import altair as alt
import cv2
import h5py
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

st.set_page_config(
    page_title="Duygu Analizi",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================================
# AYARLAR
# =====================================================================
# Sıra FER2013 ile aynı olmalı: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
DUYGULAR = ["Kızgın", "İğrenme", "Korku", "Mutlu", "Üzgün", "Şaşkın", "Nötr"]
DUYGU_ASCII = ["Kizgin", "Igrenme", "Korku", "Mutlu", "Uzgun", "Saskin", "Notr"]  # görüntü üstüne yazmak için
DUYGU_EMOJI = {"Kızgın": "😠", "İğrenme": "🤢", "Korku": "😨", "Mutlu": "😄",
               "Üzgün": "😢", "Şaşkın": "😲", "Nötr": "😐"}
DUYGU_RENK = {"Kızgın": "#f43f5e", "İğrenme": "#84cc16", "Korku": "#a855f7", "Mutlu": "#10b981",
              "Üzgün": "#3b82f6", "Şaşkın": "#f59e0b", "Nötr": "#64748b"}
YAS_RENK = ["#f43f5e", "#f59e0b", "#10b981", "#3b82f6", "#8b5cf6", "#ec4899", "#14b8a6"]
ESKI_YAS_GRUPLARI = ["0-12", "13-19", "20-35", "36-55", "55+"]  # v1 modeli (UTKFace)

GIRIS_BOYUT = (48, 48)  # v1 modelleri
CANLI_KAYIT_ARALIGI = 2  # canlı modda kaç saniyede bir kayıt alınsın

# v1 modelleri için Colab'daki "TEST DOGRULUGU" değerleri (v2 modelleri kendi bilgi dosyasından okunur)
ESKI_BASARI = {"duygu": 60, "yas": 58}

SAYFALAR = ["🏠 Ana Sayfa", "📁 Fotoğraf Yükle", "📸 Anlık Çekim",
            "🎥 Canlı Kamera", "🔬 Ön İşleme Lab", "📊 Raporlar", "🧠 Model Bilgisi"]

# YuNet: OpenCV'nin derin öğrenme tabanlı yüz bulucusu (ilk çalıştırmada otomatik indirilir, ~230 KB)
YUNET_DOSYA = "face_detection_yunet_2023mar.onnx"
YUNET_ADRESLER = [
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
]
TESPIT_YUNET, TESPIT_HAAR = "YuNet (derin öğrenme)", "Haar Cascade (klasik)"

# =====================================================================
# TASARIM (CSS)
# =====================================================================
st.markdown("""
<style>
.stApp {background: linear-gradient(180deg, #faf5ff 0%, #f0f7ff 55%, #fff7ed 100%);}
.block-container {padding-top: 2rem; max-width: 1320px;}

section[data-testid="stSidebar"] {background: linear-gradient(180deg, #7c3aed 0%, #c026d3 55%, #f43f5e 100%);}
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] div {color: #ffffff;}
section[data-testid="stSidebar"] hr {border-color: rgba(255,255,255,.35);}

.stButton button, .stDownloadButton button {border-radius: 12px; font-weight: 600; width: 100%;}
div[data-testid="stCameraInput"] video, div[data-testid="stCameraInput"] img {border-radius: 16px;}
div[data-testid="stImage"] img {border-radius: 16px;}
div[data-testid="stVerticalBlockBorderWrapper"] {background: #ffffff; border-radius: 18px;}

.hero {background: linear-gradient(120deg, #ff6b6b 0%, #f06595 30%, #845ef7 65%, #339af0 100%);
       border-radius: 26px; padding: 42px 42px; color: white; margin-bottom: 26px;
       box-shadow: 0 18px 45px rgba(132, 94, 247, .35);}
.hero h1 {color: white; font-size: 2.7rem; font-weight: 800; margin: 0 0 8px 0; padding: 0;}
.hero p {font-size: 1.1rem; opacity: .95; margin: 0; max-width: 780px;}
.hero .rozet {display: inline-block; background: rgba(255,255,255,.25); padding: 5px 14px;
              border-radius: 999px; font-size: .8rem; margin-bottom: 14px; font-weight: 700; letter-spacing: .04em;}

.kart {background: #ffffff; border-radius: 18px; padding: 20px 22px; height: 100%;
       box-shadow: 0 8px 26px rgba(30, 27, 75, .08); border-top: 5px solid var(--renk, #7c3aed);}
.kart h4 {margin: 6px 0; font-size: 1.08rem; color: #1e1b4b; padding: 0;}
.kart p {color: #64748b; font-size: .92rem; margin: 0;}
.kart .ikon {font-size: 2rem;}

.kpi {background: #ffffff; border-radius: 18px; padding: 18px 20px;
      box-shadow: 0 8px 26px rgba(30, 27, 75, .08); border-left: 6px solid var(--renk, #7c3aed);}
.kpi .etiket {color: #64748b; font-size: .85rem; font-weight: 600;}
.kpi .deger {color: var(--renk, #7c3aed); font-size: 1.9rem; font-weight: 800; margin-top: 4px;}
.kpi .alt {color: #94a3b8; font-size: .8rem;}

.yan-kpi {background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.3);
          border-radius: 16px; padding: 14px 16px;}
.yan-kpi .etiket {font-size: .8rem; opacity: .9;}
.yan-kpi .deger {font-size: 1.9rem; font-weight: 800;}
.yan-kpi .alt {font-size: .8rem; opacity: .9;}

.sayfa-baslik {margin-bottom: 18px;}
.sayfa-baslik .ad {font-size: 2rem; font-weight: 800;
                   background: linear-gradient(90deg, #7c3aed, #db2777, #f97316);
                   -webkit-background-clip: text; background-clip: text; color: transparent;}
.sayfa-baslik .ac {color: #64748b; margin-top: 2px;}

.adim {text-align: center; background: #ffffff; border-radius: 16px; padding: 16px 10px; height: 100%;
       box-shadow: 0 8px 26px rgba(30, 27, 75, .07);}
.adim .no {display: inline-block; width: 32px; height: 32px; line-height: 32px; border-radius: 50%;
           background: var(--renk, #7c3aed); color: white; font-weight: 800; font-size: .9rem;}
.adim .ad {font-weight: 700; margin-top: 8px; color: #1e1b4b;}
.adim .ac {color: #64748b; font-size: .8rem;}

.cubuk-satir {display: flex; align-items: center; gap: 10px; margin: 6px 0; font-size: .88rem;}
.cubuk-satir .ad {width: 96px; color: #334155; white-space: nowrap; font-weight: 500;}
.cubuk-satir .cubuk {flex: 1; height: 11px; background: #eef0f6; border-radius: 999px; overflow: hidden;}
.cubuk-satir .dolu {height: 100%; border-radius: 999px;}
.cubuk-satir .yuzde {width: 46px; text-align: right; color: #1e1b4b; font-weight: 600;}

.yuz-ust {display: flex; align-items: center; gap: 14px; margin-bottom: 10px;}
.yuz-ust .emoji {font-size: 2.9rem; line-height: 1;}
.yuz-ust .duygu {font-size: 1.45rem; font-weight: 800;}
.rozet-yas {display: inline-block; background: #ede9fe; color: #5b21b6; font-weight: 600;
            padding: 3px 12px; border-radius: 999px; font-size: .8rem; margin-top: 4px;}

.bos {text-align: center; padding: 60px 20px; border: 2px dashed #c4b5fd; border-radius: 20px;
      color: #64748b; background: #ffffff;}
.bos .ikon {font-size: 3rem;}
.bos .ad {font-size: 1.15rem; font-weight: 700; color: #1e1b4b; margin-top: 8px;}

.marka {font-size: 1.5rem; font-weight: 800;}
.marka-alt {font-size: .85rem; opacity: .9; margin-bottom: 18px;}
.gizlilik {background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.3);
           border-radius: 14px; padding: 12px 14px; font-size: .8rem; margin-top: 18px;}
.ozet {background: linear-gradient(120deg, #10b981, #06b6d4); color: white;
       border-radius: 16px; padding: 14px 18px; margin-bottom: 14px; box-shadow: 0 10px 25px rgba(16,185,129,.3);}
.ozet b {font-size: 1.15rem;}
</style>
""", unsafe_allow_html=True)


# =====================================================================
# MODELLER
# =====================================================================
# Colab ile bilgisayardaki Keras sürümleri farklı olabildiği için modeli load_model ile değil,
# mimariyi burada kurup sadece ağırlıkları okuyarak yüklüyoruz.

def cnn_olustur(sinif_sayisi):
    """Eğitimdeki mimarinin aynısı (veri artırma katmanları hariç, onlar sadece eğitimde çalışır)."""
    return models.Sequential([
        layers.Input((48, 48, 1)),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(), layers.Dropout(0.25),

        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(), layers.Dropout(0.25),

        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(), layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(sinif_sayisi, activation="softmax"),
    ])


def _ozellik_oku(grup, ad):
    """HDF5 özelliğini (gerekirse parçalı kaydedilmiş hâlini) metin listesi olarak okur."""
    if ad in grup.attrs:
        degerler = list(grup.attrs[ad])
    else:
        degerler, i = [], 0
        while f"{ad}{i}" in grup.attrs:
            degerler.extend(grup.attrs[f"{ad}{i}"])
            i += 1
    return [d.decode("utf8") if isinstance(d, bytes) else str(d) for d in degerler]


def agirliklari_yukle(model, dosya):
    """h5 dosyasındaki Conv2D / BatchNormalization / Dense ağırlıklarını sırayla modele aktarır."""
    with h5py.File(dosya, "r") as f:
        g = f["model_weights"] if "model_weights" in f else f
        kayitli = []
        for katman in _ozellik_oku(g, "layer_names"):
            agirlik_adlari = _ozellik_oku(g[katman], "weight_names")
            if not agirlik_adlari:
                continue
            if not katman.startswith(("conv2d", "batch_normalization", "dense")):
                continue  # random_flip vb. veri artırma katmanları
            kayitli.append((katman, [np.array(g[katman][a]) for a in agirlik_adlari]))

    hedef = [k for k in model.layers if k.weights]
    if len(hedef) != len(kayitli):
        raise ValueError(f"{dosya}: katman sayısı uyuşmuyor "
                         f"(modelde {len(hedef)}, dosyada {len(kayitli)}: {[k for k, _ in kayitli]})")
    for katman, (ad, agirliklar) in zip(hedef, kayitli):
        try:
            katman.set_weights(agirliklar)
        except ValueError as e:
            raise ValueError(f"{dosya}: '{ad}' katmanı yüklenemedi: {e}")
    return model


def v2_model_kur(sinif_sayisi, boyut):
    """v2: MobileNetV2 tabanı + sınıflandırma başlığı (Colab'daki model_kur ile birebir aynı)."""
    taban = MobileNetV2(input_shape=(boyut, boyut, 3), include_top=False, weights=None)
    giris = layers.Input((boyut, boyut, 3))
    x = layers.Rescaling(1 / 127.5, offset=-1)(giris)
    x = taban(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    cikis = layers.Dense(sinif_sayisi, activation="softmax")(x)
    return models.Model(giris, cikis)


def _boyutlandir(img, boyut):
    interp = cv2.INTER_AREA if img.shape[0] > boyut else cv2.INTER_LINEAR
    return cv2.resize(img, (boyut, boyut), interpolation=interp)


class Tahminci:
    """v2 dosyaları (npz + json) varsa onları, yoksa v1 (.h5) modelini kullanır."""

    def __init__(self, ad, eski_dosya, eski_siniflar, eski_basari, v1_zorla=False):
        npz, bilgi_dosya = f"{ad}_v2_agirliklar.npz", f"{ad}_v2_bilgi.json"
        if not v1_zorla and os.path.exists(npz) and os.path.exists(bilgi_dosya):
            with open(bilgi_dosya, encoding="utf-8") as f:
                self.bilgi = json.load(f)
            self.surum = "v2"
            self.siniflar = self.bilgi["siniflar"]
            self.boyut = int(self.bilgi["boyut"])
            self.renkli = self.bilgi["renk"] == "renkli"
            self.model = v2_model_kur(len(self.siniflar), self.boyut)
            with np.load(npz) as d:
                agirliklar = [d[f"arr_{i}"] for i in range(len(d.files))]
            self.model.set_weights(agirliklar)
            self.basari = self.bilgi.get("test_dogrulugu")
        else:
            self.surum = "v1"
            self.siniflar = eski_siniflar
            self.bilgi = {"mimari": "Kendi CNN'imiz", "boyut": 48, "renk": "gri"}
            self.renkli = False
            self.model = agirliklari_yukle(cnn_olustur(len(eski_siniflar)), eski_dosya)
            self.basari = eski_basari
        self.onek = f"{ad}_v2" if self.surum == "v2" else ad

    def girdi(self, gri_kesit, rgb_kesit):
        if self.surum == "v1":
            return yuz_hazirla(gri_kesit)
        if self.renkli:
            x = _boyutlandir(rgb_kesit, self.boyut)
        else:
            x = _boyutlandir(cv2.equalizeHist(gri_kesit), self.boyut)
            x = np.repeat(x[..., None], 3, axis=-1)
        return x.astype("float32")[None]  # 0-255 aralığında; ölçekleme modelin içinde

    def tahmin(self, gri_kesit, rgb_kesit):
        """Yüzün kendisi + aynalanmış hali birlikte tahmin edilir, olasılıkların ortalaması alınır
        (test-time augmentation: tek bir görüntüye göre daha kararlı sonuç verir)."""
        x = self.girdi(gri_kesit, rgb_kesit)
        ikili = np.concatenate([x, x[:, :, ::-1]])
        return np.asarray(self.model(ikili, training=False)).mean(axis=0)


@st.cache_resource(show_spinner="Modeller yükleniyor...")
def modelleri_yukle():
    """İki sürümü de yükler: v2 (varsa) ve v1. Kenar çubuğundan hangisinin kullanılacağı seçilir."""
    modeller = {}
    d2 = Tahminci("duygu", "duygu_model.h5", DUYGULAR, ESKI_BASARI["duygu"])
    y2 = Tahminci("yas", "yas_model.h5", ESKI_YAS_GRUPLARI, ESKI_BASARI["yas"])
    if d2.surum == "v2" or y2.surum == "v2":
        modeller["v2"] = (d2, y2)
    modeller["v1"] = (Tahminci("duygu", "duygu_model.h5", DUYGULAR, ESKI_BASARI["duygu"], v1_zorla=True),
                      Tahminci("yas", "yas_model.h5", ESKI_YAS_GRUPLARI, ESKI_BASARI["yas"], v1_zorla=True))
    yuz = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return modeller, yuz


MODELLER, yuz_tespit = modelleri_yukle()
SURUM_ADLARI = {"v2": "v2 · MobileNetV2 (büyük veri)", "v1": "v1 · Kendi CNN'imiz"}


@st.cache_resource(show_spinner="Yüz tespit modeli (YuNet) hazırlanıyor...")
def yunet_yukle():
    if not os.path.exists(YUNET_DOSYA):
        for adres in YUNET_ADRESLER:
            try:
                urllib.request.urlretrieve(adres, YUNET_DOSYA + ".tmp")
                if os.path.getsize(YUNET_DOSYA + ".tmp") > 100_000:  # hata sayfası değil, gerçek model
                    os.replace(YUNET_DOSYA + ".tmp", YUNET_DOSYA)
                    break
            except Exception:
                pass
        if os.path.exists(YUNET_DOSYA + ".tmp"):
            os.remove(YUNET_DOSYA + ".tmp")
    if not os.path.exists(YUNET_DOSYA) or not hasattr(cv2, "FaceDetectorYN"):
        return None
    try:
        return cv2.FaceDetectorYN.create(YUNET_DOSYA, "", (320, 320), 0.8, 0.3, 50)
    except cv2.error:
        return None


yunet = yunet_yukle()
TESPIT_SECENEKLERI = [TESPIT_YUNET, TESPIT_HAAR] if yunet is not None else [TESPIT_HAAR]


# =====================================================================
# OTURUM DURUMU
# =====================================================================
ss = st.session_state
for anahtar, varsayilan in {"kayitlar": [], "cam_key": 0, "yukle_key": 0, "cekim": None,
                            "yukleme": None, "canli": False, "mod": SAYFALAR[0],
                            "tespit": TESPIT_SECENEKLERI[0], "esik": 0.8,
                            "noktalar": True, "hizala": True}.items():
    if anahtar not in ss:
        ss[anahtar] = varsayilan
if ss.tespit not in TESPIT_SECENEKLERI:
    ss.tespit = TESPIT_SECENEKLERI[0]
if "surum" not in ss or ss.surum not in MODELLER:
    ss.surum = next(iter(MODELLER))

# Seçili sürümün modelleri (kenar çubuğundaki "Model sürümü" ile değişir)
duygu_model, yas_model = MODELLER[ss.surum]
YAS_GRUPLARI = yas_model.siniflar
MODEL_BASARI = {"duygu": f"%{duygu_model.basari}", "yas": f"%{yas_model.basari}"}


def git(sayfa):
    ss.mod = sayfa


def yeni_cekim():
    ss.cekim = None
    ss.cam_key += 1


def yeni_yukleme():
    ss.yukleme = None
    ss.yukle_key += 1


def canli_ayarla(durum):
    ss.canli = durum


def kayitlari_temizle():
    ss.kayitlar = []


# =====================================================================
# GÖRÜNTÜ İŞLEME
# =====================================================================
def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def yuz_hazirla(gri_yuz):
    """Ön işleme: histogram eşitleme -> 48x48 -> 0-1 normalizasyon"""
    yuz = cv2.equalizeHist(gri_yuz)
    yuz = cv2.resize(yuz, GIRIS_BOYUT).astype("float32") / 255.0
    return yuz.reshape(1, GIRIS_BOYUT[0], GIRIS_BOYUT[1], 1)


def kayit_ekle(sonuclar, kaynak):
    zaman = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for s in sonuclar:
        ss.kayitlar.append({"zaman": zaman, "kaynak": kaynak, "duygu": s["duygu"],
                            "yas_grubu": s["yas_grubu"], "guven": round(s["guven"], 2)})


def yuz_bul(rgb):
    """Seçili yöntemle yüzleri bulur. Her yüz: kutu (x, y, w, h), güven skoru, 5 yüz noktası."""
    H, W = rgb.shape[:2]
    yuzler = []
    if ss.tespit == TESPIT_YUNET and yunet is not None:
        yunet.setInputSize((W, H))
        yunet.setScoreThreshold(float(ss.esik))
        _, bulunan = yunet.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        for r in (bulunan if bulunan is not None else []):
            x0, y0 = max(0, int(r[0])), max(0, int(r[1]))
            x1, y1 = min(W, int(r[0] + r[2])), min(H, int(r[1] + r[3]))
            if x1 - x0 >= 20 and y1 - y0 >= 20:
                yuzler.append({"kutu": (x0, y0, x1 - x0, y1 - y0), "skor": float(r[14]),
                               "noktalar": np.array(r[4:14], dtype="float32").reshape(5, 2)})
    else:
        gri = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        for (x, y, w, h) in yuz_tespit.detectMultiScale(gri, scaleFactor=1.2, minNeighbors=5, minSize=(40, 40)):
            yuzler.append({"kutu": (int(x), int(y), int(w), int(h)), "skor": None, "noktalar": None})
    return yuzler


def kare_kutu(kutu, W, H):
    """Kutuyu merkezini koruyarak kareye çevirir (yeniden boyutlandırırken yüz bozulmasın)."""
    x, y, w, h = kutu
    k = max(w, h)
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(max(0, cx - k / 2)), int(max(0, cy - k / 2))
    x1, y1 = int(min(W, cx + k / 2)), int(min(H, cy + k / 2))
    return x0, y0, x1 - x0, y1 - y0


def hizala(rgb, yuz):
    """Göz noktalarını yatay hale getirecek şekilde görüntüyü döndürür. (döndürülmüş görüntü, açı)"""
    if not ss.hizala or yuz["noktalar"] is None:
        return rgb, 0.0
    g1, g2 = yuz["noktalar"][0], yuz["noktalar"][1]
    sol, sag = (g1, g2) if g1[0] < g2[0] else (g2, g1)
    aci = math.degrees(math.atan2(sag[1] - sol[1], sag[0] - sol[0]))
    if abs(aci) < 3 or abs(aci) > 45:
        return rgb, aci
    merkez = (float((sol[0] + sag[0]) / 2), float((sol[1] + sag[1]) / 2))
    M = cv2.getRotationMatrix2D(merkez, aci, 1.0)
    return cv2.warpAffine(rgb, M, (rgb.shape[1], rgb.shape[0]), borderMode=cv2.BORDER_REFLECT), aci


def yuz_kesitleri(rgb, yuz):
    """Bir yüz için model girdilerini hazırlar: hizalama -> kare kırpma -> gri / kenar boşluklu renkli."""
    H, W = rgb.shape[:2]
    hizali, aci = hizala(rgb, yuz)
    x, y, w, h = kare_kutu(yuz["kutu"], W, H)
    if yuz["noktalar"] is not None:
        # YuNet kutusu kaştan çeneye kadar dar; eğitim fotoğrafları alın ve çevresini de içeriyor
        d = int(0.12 * w)
        rgb_yuz = hizali[max(0, y - d):y + h + d, max(0, x - d):x + w + d]
    else:
        rgb_yuz = hizali[y:y + h, x:x + w]
    gri_yuz = cv2.cvtColor(rgb_yuz, cv2.COLOR_RGB2GRAY)
    p = int(0.2 * w)  # yaş modeli (v2) kenar boşluklu yüzle eğitildi (FairFace)
    rgb_pay = hizali[max(0, y - p):y + h + p, max(0, x - p):x + w + p]
    return {"hizali": hizali, "aci": aci, "kare": (x, y, w, h), "rgb_yuz": rgb_yuz,
            "gri_yuz": gri_yuz, "rgb_pay": rgb_pay}


def noktalari_ciz(goruntu, noktalar, kalinlik):
    r = max(2, kalinlik + 1)
    for (px, py) in noktalar:
        cv2.circle(goruntu, (int(px), int(py)), r + 1, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(goruntu, (int(px), int(py)), r, (236, 72, 153), -1, cv2.LINE_AA)


def analiz_et(rgb, kaydet=True, kaynak=""):
    """RGB görüntüdeki yüzleri bulur, duygu ve yaş grubunu tahmin edip renkli çerçeveyle çizer."""
    goruntu = rgb.copy()
    H, W = goruntu.shape[:2]
    kalinlik = max(2, round(min(H, W) / 250))
    yazi_boyu = max(0.5, min(H, W) / 750)

    sonuclar = []
    for yuz in yuz_bul(rgb):
        k = yuz_kesitleri(rgb, yuz)
        if k["gri_yuz"].size == 0:
            continue
        d_ol = duygu_model.tahmin(k["gri_yuz"], k["rgb_yuz"])
        y_ol = yas_model.tahmin(k["gri_yuz"], k["rgb_pay"])
        di, yi = int(np.argmax(d_ol)), int(np.argmax(y_ol))
        duygu = DUYGULAR[di]
        renk = hex_rgb(DUYGU_RENK[duygu])

        # Çerçeve + etiket kutusu
        x, y, w, h = k["kare"]
        cv2.rectangle(goruntu, (x, y), (x + w, y + h), renk, kalinlik)
        if ss.noktalar and yuz["noktalar"] is not None:
            noktalari_ciz(goruntu, yuz["noktalar"], kalinlik)
        etiket = f"{DUYGU_ASCII[di]} %{d_ol[di] * 100:.0f} | {YAS_GRUPLARI[yi]}"
        (tw, th), bl = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, yazi_boyu, max(1, kalinlik - 1))
        ust = max(y - th - bl - 10, 0)
        cv2.rectangle(goruntu, (x, ust), (x + tw + 12, ust + th + bl + 10), renk, -1)
        cv2.putText(goruntu, etiket, (x + 6, ust + th + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    yazi_boyu, (15, 15, 25), max(1, kalinlik - 1), cv2.LINE_AA)

        sonuclar.append({"duygu": duygu, "yas_grubu": YAS_GRUPLARI[yi], "guven": float(d_ol[di]),
                         "olasiliklar": d_ol, "yas_olasiliklar": y_ol, "kesit": k["rgb_pay"].copy(),
                         "skor": yuz["skor"], "aci": k["aci"]})

    if kaydet and sonuclar:
        kayit_ekle(sonuclar, kaynak)
    return goruntu, sonuclar


# =====================================================================
# ARAYÜZ PARÇALARI
# =====================================================================
def sayfa_basligi(ad, aciklama):
    st.markdown(f'<div class="sayfa-baslik"><div class="ad">{ad}</div>'
                f'<div class="ac">{aciklama}</div></div>', unsafe_allow_html=True)


def cubuklar_html(olasiliklar, isimler, renkler):
    sira = np.argsort(olasiliklar)[::-1]
    satirlar = ""
    for i in sira:
        yuzde = float(olasiliklar[i]) * 100
        satirlar += (f'<div class="cubuk-satir"><span class="ad">{isimler[i]}</span>'
                     f'<div class="cubuk"><div class="dolu" style="width:{yuzde:.1f}%;background:{renkler[i]}"></div></div>'
                     f'<span class="yuzde">%{yuzde:.0f}</span></div>')
    return satirlar


def duygu_cubuklari(olasiliklar):
    isimler = [f"{DUYGU_EMOJI[d]} {d}" for d in DUYGULAR]
    return cubuklar_html(olasiliklar, isimler, [DUYGU_RENK[d] for d in DUYGULAR])


def yas_cubuklari(olasiliklar):
    return cubuklar_html(olasiliklar, YAS_GRUPLARI, YAS_RENK[:len(YAS_GRUPLARI)])


def yuz_karti(no, s):
    with st.container(border=True):
        sol, sag = st.columns([1, 2.4], gap="medium")
        sol.image(s["kesit"], width="stretch", caption=f"Yüz {no}")
        renk = DUYGU_RENK[s["duygu"]]
        sag.markdown(
            f'<div class="yuz-ust"><div class="emoji">{DUYGU_EMOJI[s["duygu"]]}</div>'
            f'<div><div class="duygu" style="color:{renk}">{s["duygu"]} %{s["guven"] * 100:.0f}</div>'
            f'<span class="rozet-yas">👤 Yaş grubu: {s["yas_grubu"]}</span></div></div>'
            f'{duygu_cubuklari(s["olasiliklar"])}',
            unsafe_allow_html=True)
        bilgi = []
        if s.get("skor") is not None:
            bilgi.append(f"🎯 Tespit güveni %{s['skor'] * 100:.0f}")
        if s.get("aci") and abs(s["aci"]) >= 3:
            bilgi.append(f"↻ {s['aci']:.0f}° hizalandı")
        if bilgi:
            sag.caption(" · ".join(bilgi))
        with sag.expander("Yaş grubu olasılıkları"):
            st.markdown(yas_cubuklari(s["yas_olasiliklar"]), unsafe_allow_html=True)


def sonuc_ekrani(goruntu, sonuclar):
    sol, sag = st.columns([3, 2], gap="large")
    sol.image(goruntu, channels="RGB", width="stretch")
    with sag:
        if not sonuclar:
            st.markdown('<div class="bos"><div class="ikon">🔍</div><div class="ad">Yüz bulunamadı</div>'
                        '<div>Yüzün kameraya dönük ve iyi aydınlatılmış olduğu bir görüntü deneyin.</div></div>',
                        unsafe_allow_html=True)
            return
        sayac = pd.Series([s["duygu"] for s in sonuclar]).value_counts()
        st.markdown(f'<div class="ozet">✅ <b>{len(sonuclar)} yüz bulundu</b><br>'
                    f'<span>Baskın duygu: {DUYGU_EMOJI[sayac.index[0]]} {sayac.index[0]}</span></div>',
                    unsafe_allow_html=True)
        for i, s in enumerate(sonuclar, 1):
            yuz_karti(i, s)


def kpi(etiket, deger, alt="", renk="#7c3aed"):
    return (f'<div class="kpi" style="--renk:{renk}"><div class="etiket">{etiket}</div>'
            f'<div class="deger">{deger}</div><div class="alt">{alt}</div></div>')


def bos_durum(ikon, ad, aciklama):
    st.markdown(f'<div class="bos"><div class="ikon">{ikon}</div><div class="ad">{ad}</div>'
                f'<div>{aciklama}</div></div>', unsafe_allow_html=True)


# =====================================================================
# KENAR ÇUBUĞU
# =====================================================================
with st.sidebar:
    st.markdown('<div class="marka">😊 Duygu Analizi</div>'
                '<div class="marka-alt">Duygu & Yaş Tanıma Sistemi</div>', unsafe_allow_html=True)
    st.radio("Menü", SAYFALAR, key="mod")
    if len(MODELLER) > 1:
        st.radio("🧠 Model sürümü", list(MODELLER), key="surum", format_func=lambda k: SURUM_ADLARI[k],
                 help="Aynı yüzü iki sürümle analiz edip farkı karşılaştırabilirsin.")
    with st.expander("⚙️ Yüz tespit ayarları"):
        st.radio("Yöntem", TESPIT_SECENEKLERI, key="tespit")
        if yunet is None:
            st.caption("YuNet modeli indirilemedi; klasik yöntem kullanılıyor.")
        st.slider("YuNet güven eşiği", 0.5, 0.95, step=0.05, key="esik",
                  disabled=ss.tespit != TESPIT_YUNET, help="Yükseltirsen yalnızca çok net yüzler algılanır.")
        st.toggle("Yüz noktalarını göster", key="noktalar", disabled=ss.tespit != TESPIT_YUNET)
        st.toggle("Yüzü hizala (göz hizası)", key="hizala", disabled=ss.tespit != TESPIT_YUNET)
    st.divider()
    toplam = len(ss.kayitlar)
    son = ss.kayitlar[-1] if ss.kayitlar else None
    son_yazi = f"Son: {DUYGU_EMOJI[son['duygu']]} {son['duygu']}, {son['yas_grubu']}" if son else "Henüz analiz yok"
    st.markdown(f'<div class="yan-kpi"><div class="etiket">Toplam kayıt</div>'
                f'<div class="deger">{toplam}</div><div class="alt">{son_yazi}</div></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="gizlilik">🔒 <b>Anonim analiz</b><br>Fotoğraflar kaydedilmez; '
                'yalnızca duygu ve yaş grubu etiketleri tutulur (KVKK uyumlu yaklaşım).</div>',
                unsafe_allow_html=True)

mod = ss.mod
if mod != "🎥 Canlı Kamera":
    ss.canli = False  # başka sayfaya geçince kamera kapansın

# =====================================================================
# SAYFA: ANA SAYFA
# =====================================================================
if mod == "🏠 Ana Sayfa":
    st.markdown("""
    <div class="hero">
      <div class="rozet">GÖRÜNTÜ İŞLEME • DERİN ÖĞRENME</div>
      <h1>😊 Duygu Analizi</h1>
      <p>Kamera görüntüsündeki veya fotoğraftaki kişilerin duygu durumunu ve yaş grubunu, kendi eğittiğimiz
      evrişimli sinir ağları (CNN) ile gerçek zamanlı olarak analiz eder ve sonuçları anonim olarak raporlar.</p>
    </div>""", unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    d_veri = "FER2013 + AffectNet · ~64 bin yüz" if duygu_model.surum == "v2" else "FER2013 · ~35 bin yüz"
    y_veri = "FairFace + UTKFace · ~120 bin yüz" if yas_model.surum == "v2" else "UTKFace · ~23 bin yüz"
    k1.markdown(kpi("Duygu sınıfı", len(DUYGULAR), d_veri, "#f43f5e"), unsafe_allow_html=True)
    k2.markdown(kpi("Yaş grubu", len(YAS_GRUPLARI), y_veri, "#f59e0b"), unsafe_allow_html=True)
    k3.markdown(kpi("Duygu modeli doğruluğu", MODEL_BASARI["duygu"], "Test verisi", "#10b981"), unsafe_allow_html=True)
    k4.markdown(kpi("Yaş modeli doğruluğu", MODEL_BASARI["yas"], "Test verisi", "#3b82f6"), unsafe_allow_html=True)

    st.write("")
    st.markdown("#### Nasıl çalışır?")
    adimlar = [("Yüz Tespiti", "YuNet / Haar Cascade"), ("Ön İşleme", "Gri ton, histogram eşitleme"),
               ("Duygu CNN", f"{len(DUYGULAR)} duygu sınıfı"), ("Yaş CNN", f"{len(YAS_GRUPLARI)} yaş grubu"), ("Raporlama", "Grafik ve CSV")]
    for kol, (i, (ad, ac)) in zip(st.columns(5), enumerate(adimlar, 1)):
        kol.markdown(f'<div class="adim" style="--renk:{YAS_RENK[i - 1]}"><span class="no">{i}</span><div class="ad">{ad}</div>'
                     f'<div class="ac">{ac}</div></div>', unsafe_allow_html=True)

    st.write("")
    st.markdown("#### Hemen başla")
    b1, b2, b3 = st.columns(3)
    with b1:
        st.markdown('<div class="kart" style="--renk:#f43f5e"><div class="ikon">📁</div><h4>Fotoğraf Yükle</h4>'
                    '<p>Grup fotoğraflarında birden fazla yüzü tek seferde analiz et.</p></div>', unsafe_allow_html=True)
        st.button("Fotoğraf yükle", key="g1", on_click=git, args=("📁 Fotoğraf Yükle",))
    with b2:
        st.markdown('<div class="kart" style="--renk:#8b5cf6"><div class="ikon">📸</div><h4>Anlık Çekim</h4>'
                    '<p>Kameradan tek kare çek, sonucu ayrıntılı incele.</p></div>', unsafe_allow_html=True)
        st.button("Fotoğraf çek", key="g2", on_click=git, args=("📸 Anlık Çekim",))
    with b3:
        st.markdown('<div class="kart" style="--renk:#3b82f6"><div class="ikon">🎥</div><h4>Canlı Kamera</h4>'
                    '<p>Gerçek zamanlı analiz; sonuçlar otomatik olarak rapora eklenir.</p></div>', unsafe_allow_html=True)
        st.button("Canlı analizi başlat", key="g3", on_click=git, args=("🎥 Canlı Kamera",))

# =====================================================================
# SAYFA: FOTOĞRAF YÜKLE
# =====================================================================
elif mod == "📁 Fotoğraf Yükle":
    sayfa_basligi("📁 Fotoğraf Yükle", "Bilgisayarından bir fotoğraf seç; tüm yüzler otomatik bulunup analiz edilir.")

    if ss.yukleme is None:
        dosya = st.file_uploader("Fotoğraf seçin (JPG / PNG)", type=["jpg", "jpeg", "png"],
                                 key=f"yukle_{ss.yukle_key}")
        st.caption("💡 İpucu: Yüzlerin net ve önden göründüğü fotoğraflar en iyi sonucu verir.")
        if dosya:
            rgb = np.array(Image.open(dosya).convert("RGB"))
            if rgb.shape[1] > 1400:
                oran = 1400 / rgb.shape[1]
                rgb = cv2.resize(rgb, None, fx=oran, fy=oran)
            with st.spinner("Analiz ediliyor..."):
                ss.yukleme = analiz_et(rgb, True, "Fotoğraf")
            st.rerun()
    else:
        c1, c2, _ = st.columns([1.2, 1, 3])
        c1.button("⬅️ Başka fotoğraf yükle", on_click=yeni_yukleme, type="primary")
        c2.button("📊 Raporlara git", on_click=git, args=("📊 Raporlar",))
        st.write("")
        sonuc_ekrani(*ss.yukleme)

# =====================================================================
# SAYFA: ANLIK ÇEKİM
# =====================================================================
elif mod == "📸 Anlık Çekim":
    sayfa_basligi("📸 Anlık Çekim", "Kameraya bak ve fotoğraf çek; sonuç ayrıntılı olarak gösterilir.")

    if ss.cekim is None:
        _, orta, _ = st.columns([1, 3, 1])
        with orta:
            foto = st.camera_input("Fotoğraf çek", key=f"cam_{ss.cam_key}", label_visibility="collapsed")
        if foto:
            rgb = np.array(Image.open(foto).convert("RGB"))
            with st.spinner("Analiz ediliyor..."):
                ss.cekim = analiz_et(rgb, True, "Anlık")
            st.rerun()
    else:
        c1, c2, _ = st.columns([1.2, 1, 3])
        c1.button("⬅️ Yeni fotoğraf çek", on_click=yeni_cekim, type="primary")
        c2.button("📊 Raporlara git", on_click=git, args=("📊 Raporlar",))
        st.write("")
        sonuc_ekrani(*ss.cekim)

# =====================================================================
# SAYFA: CANLI KAMERA
# =====================================================================
elif mod == "🎥 Canlı Kamera":
    sayfa_basligi("🎥 Canlı Kamera",
                  f"Gerçek zamanlı analiz. Sonuçlar her {CANLI_KAYIT_ARALIGI} saniyede bir rapora eklenir.")

    c1, c2, _ = st.columns([1, 1, 4])
    c1.button("▶️ Başlat", on_click=canli_ayarla, args=(True,), disabled=ss.canli, type="primary")
    c2.button("⏹️ Durdur", on_click=canli_ayarla, args=(False,), disabled=not ss.canli)

    sol, sag = st.columns([3, 2], gap="large")
    video, panel = sol.empty(), sag.empty()

    if not ss.canli:
        with video.container():
            bos_durum("📷", "Kamera kapalı", "Analizi başlatmak için ▶️ Başlat'a tıkla.")
        panel.markdown('<div class="kart"><h4>Canlı sonuçlar</h4><p>Kamera açıldığında anlık duygu '
                       've yaş tahminleri burada görünecek.</p></div>', unsafe_allow_html=True)
    else:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
        son_kayit = son_panel = 0.0
        kare_sayisi, t0 = 0, time.time()
        try:
            while ss.canli:
                ret, frame = cap.read()
                if not ret:
                    ss.canli = False
                    st.error("Kamera açılamadı. Kamerayı kullanan başka bir uygulama (Zoom, Teams vb.) varsa kapatın.")
                    break
                rgb = cv2.flip(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), 1)  # ayna görüntüsü
                simdi = time.time()
                kaydet = simdi - son_kayit >= CANLI_KAYIT_ARALIGI
                goruntu, sonuclar = analiz_et(rgb, kaydet, "Canlı")
                if kaydet and sonuclar:
                    son_kayit = simdi
                video.image(goruntu, channels="RGB", width="stretch")

                kare_sayisi += 1
                if simdi - son_panel > 0.5:
                    fps = kare_sayisi / max(simdi - t0, 1e-6)
                    if sonuclar:
                        s = sonuclar[0]
                        icerik = (f'<div class="yuz-ust"><div class="emoji">{DUYGU_EMOJI[s["duygu"]]}</div>'
                                  f'<div><div class="duygu" style="color:{DUYGU_RENK[s["duygu"]]}">{s["duygu"]}</div>'
                                  f'<span class="rozet-yas">👤 {s["yas_grubu"]}</span></div></div>'
                                  f'{duygu_cubuklari(s["olasiliklar"])}')
                        if len(sonuclar) > 1:
                            icerik += f'<p style="margin-top:8px">+{len(sonuclar) - 1} kişi daha görüntüde</p>'
                    else:
                        icerik = '<p>🔍 Yüz aranıyor...</p>'
                    panel.markdown(f'<div class="kart"><h4>Canlı sonuçlar</h4>{icerik}'
                                   f'<p style="margin-top:12px">⚡ {fps:.1f} FPS · 📝 Toplam kayıt: {len(ss.kayitlar)}</p></div>',
                                   unsafe_allow_html=True)
                    son_panel = simdi
        finally:
            cap.release()

# =====================================================================
# SAYFA: ÖN İŞLEME LAB
# =====================================================================
elif mod == "🔬 Ön İşleme Lab":
    sayfa_basligi("🔬 Ön İşleme Laboratuvarı",
                  "Bir yüzün modele girene kadar geçtiği tüm görüntü işleme adımlarını adım adım incele.")

    def buyut(img, boyut=240):
        """Küçük model girdilerini piksel piksel görünecek şekilde büyütür."""
        return cv2.resize(img, (boyut, boyut), interpolation=cv2.INTER_NEAREST)

    def girdi_goruntusu(model, k):
        x = model.girdi(k["gri_yuz"], k["rgb_pay"] if model is yas_model else k["rgb_yuz"])[0]
        if model.surum == "v1":
            x = x[..., 0] * 255
        elif not model.renkli:
            x = x[..., 0]
        return buyut(np.clip(x, 0, 255).astype("uint8"))

    def adim(no, baslik, renk="#7c3aed"):
        st.markdown(f'<div style="display:flex;align-items:center;gap:10px;margin:18px 0 8px 0">'
                    f'<span class="no" style="display:inline-block;width:30px;height:30px;line-height:30px;'
                    f'border-radius:50%;background:{renk};color:white;font-weight:800;text-align:center">{no}</span>'
                    f'<span style="font-size:1.2rem;font-weight:800;color:#1e1b4b">{baslik}</span></div>',
                    unsafe_allow_html=True)

    kaynak = st.radio("Görüntü kaynağı", ["📁 Fotoğraf yükle", "📸 Kamera"], horizontal=True, key="lab_kaynak")
    if kaynak == "📁 Fotoğraf yükle":
        dosya = st.file_uploader("Fotoğraf seçin", type=["jpg", "jpeg", "png"], key="lab_dosya")
    else:
        _, orta, _ = st.columns([1, 2, 1])
        with orta:
            dosya = st.camera_input("Fotoğraf çek", key="lab_cam", label_visibility="collapsed")

    if not dosya:
        bos_durum("🔬", "Bir görüntü seç", "Fotoğraf yükle veya kamerayla çek; adımlar burada görünecek.")
    else:
        rgb = np.array(Image.open(dosya).convert("RGB"))
        if rgb.shape[1] > 1400:
            rgb = cv2.resize(rgb, None, fx=1400 / rgb.shape[1], fy=1400 / rgb.shape[1], interpolation=cv2.INTER_AREA)
        yuzler = yuz_bul(rgb)
        if not yuzler:
            bos_durum("🔍", "Yüz bulunamadı", "Farklı bir görüntü dene veya sol menüden tespit eşiğini düşür.")
        else:
            secim = 0
            if len(yuzler) > 1:
                secim = st.selectbox("İncelenecek yüz", range(len(yuzler)), format_func=lambda i: f"Yüz {i + 1}")
            yuz = yuzler[secim]
            k = yuz_kesitleri(rgb, yuz)
            H, W = rgb.shape[:2]
            kal = max(2, round(min(H, W) / 250))

            # 1. Tespit
            adim(1, f"Yüz tespiti — {ss.tespit}", "#f43f5e")
            isaretli = rgb.copy()
            for j, yz in enumerate(yuzler):
                x, y, w, h = kare_kutu(yz["kutu"], W, H)
                cv2.rectangle(isaretli, (x, y), (x + w, y + h), (124, 58, 237) if j == secim else (148, 163, 184), kal)
                if yz["noktalar"] is not None:
                    noktalari_ciz(isaretli, yz["noktalar"], kal)
            a, b = st.columns([3, 2], gap="large")
            a.image(isaretli, width="stretch")
            with b:
                st.markdown(kpi("Bulunan yüz", len(yuzler), ss.tespit, "#f43f5e"), unsafe_allow_html=True)
                st.write("")
                if yuz["skor"] is not None:
                    st.markdown(kpi("Tespit güveni", f"%{yuz['skor'] * 100:.0f}", "YuNet skoru", "#10b981"),
                                unsafe_allow_html=True)
                    st.write("")
                    st.markdown(kpi("Yüz noktaları", "5", "2 göz · burun · 2 ağız kenarı", "#ec4899"),
                                unsafe_allow_html=True)
                else:
                    st.info("Haar Cascade yalnızca kutu verir; güven skoru ve yüz noktaları için YuNet'i seç.")

            # 2. Hizalama
            adim(2, "Hizalama (göz hizası)", "#f59e0b")
            if yuz["noktalar"] is None:
                st.caption("Hizalama göz noktalarına ihtiyaç duyar; YuNet seçiliyken çalışır.")
            else:
                x, y, w, h = k["kare"]
                p = w // 2
                y0, y1, x0, x1 = max(0, y - p), min(H, y + h + p), max(0, x - p), min(W, x + w + p)
                a, b, c = st.columns(3, gap="large")
                a.image(rgb[y0:y1, x0:x1], caption="Önce", width="stretch")
                b.image(k["hizali"][y0:y1, x0:x1], caption=f"Sonra ({k['aci']:.1f}° döndürüldü)"
                        if abs(k["aci"]) >= 3 else "Sonra (eğim < 3°, döndürmeye gerek yok)", width="stretch")
                c.markdown(f'<div class="kart" style="--renk:#f59e0b"><h4>Neden?</h4><p>Başı eğik yüzlerde gözler '
                           f'aynı hizada değildir. Görüntü, iki göz yatay olacak şekilde döndürülür; böylece model '
                           f'her yüzü aynı duruşta görür. Ölçülen eğim: <b>{k["aci"]:.1f}°</b></p></div>',
                           unsafe_allow_html=True)

            # 3. Kırpma, gri ton, histogram eşitleme, model girdisi
            adim(3, "Kırpma → gri ton → histogram eşitleme → model girdisi", "#10b981")
            esit = cv2.equalizeHist(k["gri_yuz"])
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.image(buyut(k["rgb_yuz"]), caption="Kare kırpma", width="stretch")
            c2.image(buyut(k["gri_yuz"]), caption="Gri ton", width="stretch")
            c3.image(buyut(esit), caption="Histogram eşitleme", width="stretch")
            c4.image(girdi_goruntusu(duygu_model, k),
                     caption=f"Duygu girdisi ({duygu_model.bilgi.get('boyut')}×{duygu_model.bilgi.get('boyut')})",
                     width="stretch")
            c5.image(girdi_goruntusu(yas_model, k),
                     caption=f"Yaş girdisi ({yas_model.bilgi.get('boyut')}×{yas_model.bilgi.get('boyut')}, {yas_model.bilgi.get('renk')})",
                     width="stretch")

            with st.container(border=True):
                st.markdown("**Histogram: eşitlemeden önce ve sonra**")
                st.caption("Eşitleme, piksel parlaklıklarını 0–255 aralığına yayar; karanlık veya soluk "
                           "fotoğraflarda yüz ayrıntıları belirginleşir.")
                hist = pd.DataFrame({
                    "parlaklik": np.tile(np.arange(256), 2),
                    "piksel": np.concatenate([np.bincount(k["gri_yuz"].ravel(), minlength=256),
                                              np.bincount(esit.ravel(), minlength=256)]),
                    "durum": ["Önce"] * 256 + ["Sonra"] * 256})
                grafik = alt.Chart(hist).mark_area(opacity=0.55, interpolate="step").encode(
                    x=alt.X("parlaklik:Q", title="Parlaklık (0 = siyah, 255 = beyaz)", scale=alt.Scale(domain=[0, 255])),
                    y=alt.Y("piksel:Q", title="Piksel sayısı", stack=None),
                    color=alt.Color("durum:N", scale=alt.Scale(domain=["Önce", "Sonra"], range=["#f43f5e", "#7c3aed"]),
                                    legend=alt.Legend(title=None, orient="top")),
                ).properties(height=240)
                st.altair_chart(grafik)

            # 4. Klasik filtreler
            adim(4, "Klasik görüntü işleme filtreleri (karşılaştırma için)", "#3b82f6")
            bulanik = cv2.GaussianBlur(k["gri_yuz"], (7, 7), 0)
            kenar = cv2.Canny(bulanik, 50, 150)
            sx = cv2.Sobel(k["gri_yuz"], cv2.CV_32F, 1, 0, ksize=3)
            sy = cv2.Sobel(k["gri_yuz"], cv2.CV_32F, 0, 1, ksize=3)
            sobel = cv2.normalize(cv2.magnitude(sx, sy), None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
            _, otsu = cv2.threshold(bulanik, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            lap = cv2.convertScaleAbs(cv2.Laplacian(bulanik, cv2.CV_16S, ksize=3))
            f1, f2, f3, f4, f5 = st.columns(5)
            f1.image(buyut(bulanik), caption="Gauss bulanıklaştırma", width="stretch")
            f2.image(buyut(kenar), caption="Canny kenar tespiti", width="stretch")
            f3.image(buyut(sobel), caption="Sobel gradyanı", width="stretch")
            f4.image(buyut(lap), caption="Laplace", width="stretch")
            f5.image(buyut(otsu), caption="Otsu eşikleme", width="stretch")
            st.caption("Bu filtreler modele verilmez; CNN'in ilk katmanlarının kendi kendine öğrendiği "
                       "kenar/doku özelliklerini sezgisel olarak göstermek için eklendi.")

            # 5. Sonuç
            adim(5, "Modelin kararı", "#8b5cf6")
            d_ol = duygu_model.tahmin(k["gri_yuz"], k["rgb_yuz"])
            y_ol = yas_model.tahmin(k["gri_yuz"], k["rgb_pay"])
            di, yi = int(np.argmax(d_ol)), int(np.argmax(y_ol))
            a, b = st.columns(2, gap="large")
            with a, st.container(border=True):
                st.markdown(f'<div class="yuz-ust"><div class="emoji">{DUYGU_EMOJI[DUYGULAR[di]]}</div>'
                            f'<div><div class="duygu" style="color:{DUYGU_RENK[DUYGULAR[di]]}">{DUYGULAR[di]} '
                            f'%{d_ol[di] * 100:.0f}</div></div></div>{duygu_cubuklari(d_ol)}', unsafe_allow_html=True)
            with b, st.container(border=True):
                st.markdown(f'<div class="yuz-ust"><div class="emoji">👤</div><div><div class="duygu" '
                            f'style="color:#7c3aed">{YAS_GRUPLARI[yi]} yaş %{y_ol[yi] * 100:.0f}</div></div></div>'
                            f'{yas_cubuklari(y_ol)}', unsafe_allow_html=True)

# =====================================================================
# SAYFA: RAPORLAR
# =====================================================================
elif mod == "📊 Raporlar":
    sayfa_basligi("📊 Analiz Raporları", "Yapılan tüm analizlerin özeti: duygu, yaş ve zaman dağılımı.")

    if not ss.kayitlar:
        bos_durum("📭", "Henüz kayıt yok", "Rapor oluşması için önce bir fotoğraf yükle veya kamerayla analiz yap.")
        st.write("")
        _, orta, _ = st.columns([2, 1, 2])
        orta.button("📸 Analize başla", on_click=git, args=("📸 Anlık Çekim",), type="primary")
    else:
        df_tum = pd.DataFrame(ss.kayitlar)
        kaynaklar = sorted(df_tum["kaynak"].unique())
        secili = st.multiselect("Kaynak filtresi", kaynaklar, default=kaynaklar)
        df = df_tum[df_tum["kaynak"].isin(secili)]

        if df.empty:
            st.info("Seçili filtreye uyan kayıt yok.")
        else:
            en_duygu = df["duygu"].mode()[0]
            en_yas = df["yas_grubu"].mode()[0]
            mutlu_oran = (df["duygu"] == "Mutlu").mean() * 100
            olumsuz_oran = df["duygu"].isin(["Kızgın", "İğrenme", "Korku", "Üzgün"]).mean() * 100

            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(kpi("Toplam yüz", len(df), f"{df['zaman'].min()[11:16]} – {df['zaman'].max()[11:16]}", "#8b5cf6"),
                        unsafe_allow_html=True)
            k2.markdown(kpi("En sık duygu", f"{DUYGU_EMOJI[en_duygu]} {en_duygu}", "", DUYGU_RENK[en_duygu]), unsafe_allow_html=True)
            k3.markdown(kpi("En sık yaş grubu", en_yas, "", "#f59e0b"), unsafe_allow_html=True)
            k4.markdown(kpi("Memnuniyet", f"%{mutlu_oran:.0f}", f"Olumsuz duygu: %{olumsuz_oran:.0f}", "#10b981"),
                        unsafe_allow_html=True)
            st.write("")

            renk_olcek = alt.Scale(domain=DUYGULAR, range=[DUYGU_RENK[d] for d in DUYGULAR])
            d_df = pd.DataFrame({"duygu": DUYGULAR, "adet": [int((df["duygu"] == d).sum()) for d in DUYGULAR]})
            y_df = pd.DataFrame({"yas_grubu": YAS_GRUPLARI,
                                 "adet": [int((df["yas_grubu"] == y).sum()) for y in YAS_GRUPLARI]})

            g1, g2 = st.columns(2, gap="large")
            with g1, st.container(border=True):
                st.markdown("**Duygu dağılımı**")
                halka = alt.Chart(d_df[d_df["adet"] > 0]).mark_arc(innerRadius=70, cornerRadius=4).encode(
                    theta=alt.Theta("adet:Q"),
                    color=alt.Color("duygu:N", scale=renk_olcek, legend=alt.Legend(title=None)),
                    tooltip=[alt.Tooltip("duygu:N", title="Duygu"), alt.Tooltip("adet:Q", title="Kişi")],
                ).properties(height=300)
                st.altair_chart(halka)
            with g2, st.container(border=True):
                st.markdown("**Yaş grubu dağılımı**")
                cubuk = alt.Chart(y_df).mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8).encode(
                    x=alt.X("yas_grubu:N", sort=YAS_GRUPLARI, title="Yaş grubu", axis=alt.Axis(labelAngle=0)),
                    color=alt.Color("yas_grubu:N", scale=alt.Scale(domain=YAS_GRUPLARI, range=YAS_RENK[:len(YAS_GRUPLARI)]), legend=None),
                    y=alt.Y("adet:Q", title="Kişi sayısı"),
                    tooltip=[alt.Tooltip("yas_grubu:N", title="Yaş"), alt.Tooltip("adet:Q", title="Kişi")],
                ).properties(height=300)
                st.altair_chart(cubuk)

            g3, g4 = st.columns(2, gap="large")
            with g3, st.container(border=True):
                st.markdown("**Yaş grubuna göre duygular**")
                ct = df.groupby(["yas_grubu", "duygu"]).size().reset_index(name="adet")
                taban = alt.Chart(ct).encode(
                    x=alt.X("duygu:N", sort=DUYGULAR, title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("yas_grubu:N", sort=YAS_GRUPLARI, title=None))
                isi = taban.mark_rect(cornerRadius=6).encode(
                    color=alt.Color("adet:Q", scale=alt.Scale(scheme="purples"), legend=None),
                    tooltip=["yas_grubu", "duygu", "adet"])
                esik = ct["adet"].max() / 2
                yazi = taban.mark_text(fontSize=14, fontWeight="bold").encode(
                    text="adet:Q",
                    color=alt.condition(f"datum.adet > {esik}", alt.value("white"), alt.value("#1e1b4b")))
                st.altair_chart((isi + yazi).properties(height=280))
            with g4, st.container(border=True):
                st.markdown("**Zamana göre kişi akışı**")
                zt = df.assign(dakika=pd.to_datetime(df["zaman"]).dt.floor("min"))
                zt = zt.groupby(["dakika", "duygu"]).size().reset_index(name="adet")
                akis = alt.Chart(zt).mark_bar().encode(
                    x=alt.X("dakika:T", title="Saat", axis=alt.Axis(format="%H:%M")),
                    y=alt.Y("adet:Q", stack=True, title="Kişi sayısı"),
                    color=alt.Color("duygu:N", scale=renk_olcek, legend=None),
                    tooltip=[alt.Tooltip("dakika:T", format="%H:%M", title="Saat"), "duygu", "adet"],
                ).properties(height=280)
                st.altair_chart(akis)

            with st.expander(f"📋 Tüm kayıtlar ({len(df)})"):
                st.dataframe(df.rename(columns={"zaman": "Zaman", "kaynak": "Kaynak", "duygu": "Duygu",
                                                "yas_grubu": "Yaş grubu", "guven": "Güven"}), hide_index=True)

            c1, c2, _ = st.columns([1, 1, 3])
            c1.download_button("⬇️ CSV indir", df.to_csv(index=False).encode("utf-8-sig"),
                               "duygu_analizi.csv", "text/csv")
            c2.button("🗑️ Kayıtları temizle", on_click=kayitlari_temizle)

# =====================================================================
# SAYFA: MODEL BİLGİSİ
# =====================================================================
elif mod == "🧠 Model Bilgisi":
    sayfa_basligi("🧠 Model Bilgisi", "Modellerin eğitim süreci, başarımı ve kullanılan yöntemler.")

    def resim_goster(dosya, baslik):
        if os.path.exists(dosya):
            st.markdown(f"**{baslik}**")
            st.image(dosya, width="stretch")
        else:
            st.info(f"{dosya} bulunamadı (proje klasörüne koyarsan burada görünür).")

    def model_sekmesi(m, ad, veri_v1, renk):
        b = m.bilgi
        k1, k2, k3 = st.columns(3)
        veri = b.get("veri_setleri", veri_v1)
        k1.markdown(kpi("Test doğruluğu", f"%{m.basari}", veri, renk), unsafe_allow_html=True)
        k2.markdown(kpi("Sınıf sayısı", len(m.siniflar), " · ".join(m.siniflar), "#8b5cf6"), unsafe_allow_html=True)
        k3.markdown(kpi("Model", "MobileNetV2" if m.surum == "v2" else "Kendi CNN",
                        f"Sürüm {m.surum} · giriş {b.get('boyut')}×{b.get('boyut')} {b.get('renk')}", "#f59e0b"),
                    unsafe_allow_html=True)
        if b.get("ayri_dogruluk"):
            st.write("")
            sutunlar = st.columns(len(b["ayri_dogruluk"]) + (1 if b.get("komsu_dahil") else 0))
            for kol, (vs, dg) in zip(sutunlar, b["ayri_dogruluk"].items()):
                kol.markdown(kpi(f"{vs} testi", f"%{dg}", "Veri setine göre doğruluk", "#3b82f6"), unsafe_allow_html=True)
            if b.get("komsu_dahil"):
                sutunlar[-1].markdown(kpi("En fazla 1 grup hata", f"%{b['komsu_dahil']}",
                                          "Komşu yaş grubu doğru sayılırsa", "#10b981"), unsafe_allow_html=True)
        st.write("")
        if ad == "duygu":
            resim_goster("ornek_duygular_v2.png" if m.surum == "v2" else "ornek_duygular.png", "Veri setinden örnekler")
        a, c = st.columns(2, gap="large")
        with a:
            resim_goster(f"{m.onek}_egitim_grafigi.png", "Eğitim grafiği")
        with c:
            resim_goster(f"{m.onek}_confusion_matrix.png", "Confusion matrix")

    t1, t2, t3, t4 = st.tabs(["😄 Duygu modeli", "👤 Yaş modeli", "📈 v1 ↔ v2 karşılaştırma", "⚙️ Mimari ve ön işleme"])
    with t1:
        model_sekmesi(duygu_model, "duygu", "FER2013", "#10b981")
    with t2:
        model_sekmesi(yas_model, "yas", "UTKFace", "#3b82f6")
    with t3:
        d2, y2 = MODELLER.get("v2", MODELLER["v1"])
        tablo = pd.DataFrame({
            "": ["Duygu veri seti", "Duygu test doğruluğu", "Yaş veri seti", "Yaş grupları", "Yaş test doğruluğu",
                 "Model", "Giriş"],
            "v1 (ilk sürüm)": ["FER2013 (~35 bin)", f"%{ESKI_BASARI['duygu']}", "UTKFace (~23 bin)",
                               " · ".join(ESKI_YAS_GRUPLARI), f"%{ESKI_BASARI['yas']}",
                               "Sıfırdan eğitilen CNN", "48×48 gri"],
            "v2 (geliştirilmiş)": [d2.bilgi.get("veri_setleri", "-") if d2.surum == "v2" else "henüz eğitilmedi",
                                   f"%{d2.basari}" if d2.surum == "v2" else "-",
                                   y2.bilgi.get("veri_setleri", "-") if y2.surum == "v2" else "henüz eğitilmedi",
                                   " · ".join(y2.siniflar) if y2.surum == "v2" else "-",
                                   f"%{y2.basari}" if y2.surum == "v2" else "-",
                                   "MobileNetV2 (transfer learning)", "96×96 (duygu gri, yaş renkli)"],
        })
        st.dataframe(tablo, hide_index=True)
        st.caption("Not: Yaş gruplarının sayısı ve sınırları farklı olduğu için yaş doğrulukları birebir karşılaştırılamaz. "
                   "v2 testleri daha zor ve çeşitli (gerçek ortam) görüntüler de içerir.")
    with t4:
        a, b = st.columns(2, gap="large")
        with a, st.container(border=True):
            st.markdown("**Görüntü ön işleme adımları**")
            st.markdown("1. **Yüz tespiti:** YuNet (derin öğrenme) veya Haar Cascade (klasik); YuNet 5 yüz noktası da verir\n"
                        "2. **Hizalama ve kırpma:** Gözler yatay olacak şekilde döndürülür; duygu için kare yüz, yaş için %20 kenar boşluklu yüz kesilir\n"
                        "3. **Gri tona çevirme + histogram eşitleme** (duygu modeli): ışık farkları dengelenir\n"
                        "4. **Yeniden boyutlandırma:** v1'de 48×48, v2'de 96×96 piksel\n"
                        "5. **Normalizasyon:** Piksel değerleri modele uygun aralığa çekilir\n"
                        "6. **Veri artırma (eğitimde):** Çevirme, döndürme, yakınlaştırma, kaydırma, parlaklık/kontrast")
        with b, st.container(border=True):
            st.markdown("**Model mimarisi**")
            if duygu_model.surum == "v2" or yas_model.surum == "v2":
                st.markdown("- **Transfer learning:** ImageNet'te (1,2 milyon resim) önceden eğitilmiş MobileNetV2 tabanı\n"
                            "- Üstüne: Global Average Pooling → Dropout (0.3) → Softmax\n"
                            "- **1. aşama:** Taban dondurulur, sadece yeni katmanlar eğitilir (lr = 0.001)\n"
                            "- **2. aşama (ince ayar):** Tabanın son 60 katmanı da eğitilir (lr = 0.0001)\n"
                            "- Erken durdurma, öğrenme oranı azaltma, dengesiz sınıflar için ağırlıklandırma")
            else:
                st.markdown("- 3 evrişim bloğu: 32 → 64 → 128 filtre (her blokta 2× Conv2D + BatchNorm)\n"
                            "- Her bloktan sonra MaxPooling + Dropout (0.25)\n"
                            "- Flatten → Dense (256) → Dropout (0.5) → Softmax\n"
                            "- Optimizasyon: Adam, kayıp: sparse categorical crossentropy\n"
                            "- Erken durdurma ve öğrenme oranı azaltma")
