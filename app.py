import hashlib
import hmac
import json
import math
import secrets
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

st.set_page_config(
    page_title="Duygu Analizi",
    page_icon="◐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================================
# AYARLAR
# =====================================================================
# Sıra FER2013 ile aynı olmalı: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
DUYGULAR = ["Kızgın", "İğrenme", "Korku", "Mutlu", "Üzgün", "Şaşkın", "Nötr"]
DUYGU_ASCII = ["Kizgin", "Igrenme", "Korku", "Mutlu", "Uzgun", "Saskin", "Notr"]  # görüntü üstüne yazmak için
# Canlı, birbirinden kolay ayırt edilen duygu renkleri
DUYGU_RENK = {"Kızgın": "#d62839", "İğrenme": "#6f9a1f", "Korku": "#8e44ad", "Mutlu": "#1f9d74",
              "Üzgün": "#2b6cb0", "Şaşkın": "#e59a1c", "Nötr": "#8c7b72"}
# Yaş grupları sıralı olduğu için altından koyu bordoya giden tek yönlü skala
YAS_RENK = ["#e8b04a", "#d9824b", "#c0504d", "#9e2a3f", "#7a1f2e", "#561623", "#3a0f18"]
ESKI_YAS_GRUPLARI = ["0-12", "13-19", "20-35", "36-55", "55+"]  # v1 modeli (UTKFace)

GIRIS_BOYUT = (48, 48)  # v1 modelleri
CANLI_ANALIZ_ARALIGI = 2  # canlı modda kaç karede bir model çalışsın (arada son sonuç çizilir)

# v1 modelleri için Colab'daki "TEST DOGRULUGU" değerleri (v2/v3 kendi bilgi dosyasından okunur)
ESKI_BASARI = {"duygu": 60, "yas": 58}

SAYFALAR = ["Ana sayfa", "Fotoğraf yükle", "Anlık çekim", "Canlı kamera",
            "Ön işleme laboratuvarı", "Raporlar", "Mağaza raporu", "Model bilgisi"]

# YuNet: OpenCV'nin derin öğrenme tabanlı yüz bulucusu (ilk çalıştırmada otomatik indirilir, ~230 KB)
YUNET_DOSYA = "face_detection_yunet_2023mar.onnx"
YUNET_ADRESLER = [
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
]
TESPIT_YUNET, TESPIT_HAAR = "YuNet (derin öğrenme)", "Haar Cascade (klasik)"

# Renk paleti (arayüz): krem zemin, bordo vurgu, sıcak altın ve gül tonları
KAGIT, YUZEY, MUREKKEP, GRI, CIZGI = "#f4efe9", "#fbf8f4", "#2e2024", "#7d6d68", "#e6dbd1"
BORDO, ALTIN, GUL, KIRMIZI = "#7a1f2e", "#c9973f", "#b85c6b", "#d62839"
BORDO_KOYU = "#4d1220"
LACIVERT = BORDO_KOYU  # ısı haritalarının koyu ucu
AYLAR = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]
SAYFA_IKON = {"Ana sayfa": "home", "Fotoğraf yükle": "image", "Anlık çekim": "photo_camera",
              "Canlı kamera": "videocam", "Ön işleme laboratuvarı": "tune", "Raporlar": "bar_chart",
              "Mağaza raporu": "storefront", "Model bilgisi": "psychology"}


def logo_svg(boyut=56, donen=True, yuz=BORDO, goz="#fbf3ec"):
    """Logo: bordo bir yüz ve çevresinde 7 duygunun renginde dönen noktalar."""
    noktalar = ""
    for i, d in enumerate(DUYGULAR):
        aci = math.radians(i * 360 / len(DUYGULAR) - 90)
        noktalar += (f'<circle cx="{50 + 43 * math.cos(aci):.1f}" cy="{50 + 43 * math.sin(aci):.1f}" r="6.2" '
                     f'fill="{DUYGU_RENK[d]}"/>')
    return (f'<svg class="logo-svg" width="{boyut}" height="{boyut}" viewBox="0 0 100 100" role="img" aria-label="Duygu Analizi">'
            f'<g class="{"don" if donen else ""}">{noktalar}</g>'
            f'<circle cx="50" cy="50" r="31" fill="{yuz}"/>'
            f'<circle cx="39" cy="44" r="4" fill="{goz}"/><circle cx="61" cy="44" r="4" fill="{goz}"/>'
            f'<path d="M36 57 Q50 70 64 57" stroke="{goz}" stroke-width="4.5" fill="none" stroke-linecap="round"/></svg>')


# =====================================================================
# TASARIM: krem ve bordo, yumuşak yuvarlak kartlar, ince büyük başlıklar
# =====================================================================
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Jost:ital,wght@0,300;0,400;0,500;0,600;0,700;1,300;1,400&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,400,0,0&display=block');

html, body, .stApp, .stMarkdown, .stButton button, .stDownloadButton button, .stFormSubmitButton button, label,
input, textarea, [data-testid="stSidebar"], [data-testid="stCaptionContainer"], .stTabs button {{
    font-family: 'Jost', system-ui, sans-serif;
}}
.ms {{ font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal; line-height: 1;
       letter-spacing: normal; text-transform: none; white-space: nowrap; -webkit-font-smoothing: antialiased; }}
.stApp {{ background: {KAGIT}; color: {MUREKKEP}; }}
.block-container {{ padding-top: 1.6rem; max-width: 1320px; }}
h1, h2, h3, h4 {{ font-family: 'Jost', sans-serif; color: {MUREKKEP}; }}
h3 {{ font-weight: 500; font-size: 1.1rem; margin-top: 1.2rem; }}

/* Logo: duygu noktaları yavaşça döner */
.logo-svg .don {{ transform-origin: 50px 50px; animation: don 24s linear infinite; }}
@keyframes don {{ to {{ transform: rotate(360deg); }} }}
@media (prefers-reduced-motion: reduce) {{ .logo-svg .don {{ animation: none; }} }}

/* Kenar çubuğu */
section[data-testid="stSidebar"] {{ background: {YUZEY}; border-right: 1px solid {CIZGI}; }}
section[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 3px; }}
section[data-testid="stSidebar"] [role="radiogroup"] label {{ padding: 9px 14px; margin: 0; border-radius: 999px; width: 100%; cursor: pointer; }}
section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{ display: none; }}
section[data-testid="stSidebar"] [role="radiogroup"] label > div:not(:has([data-testid="stMarkdownContainer"])) {{ display: none; }}
section[data-testid="stSidebar"] [role="radiogroup"] label p {{ font-size: 0.98rem; color: #4a3a3d; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: #f1e4e0; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background: {BORDO}; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p,
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) span {{ color: #fff; font-weight: 500; }}
section[data-testid="stSidebar"] div[data-testid="stExpander"] details {{ border-color: {CIZGI}; background: #fff; }}

/* Düğmeler: hap biçimi */
.stButton button, .stDownloadButton button, .stFormSubmitButton button {{ border-radius: 999px; font-weight: 500;
    width: 100%; box-shadow: none; min-height: 2.6rem; letter-spacing: 0.02em; }}
.stButton button[kind="primary"], .stFormSubmitButton button {{ background: {BORDO}; border-color: {BORDO}; color: #fff; }}
.stButton button[kind="primary"]:hover, .stFormSubmitButton button:hover {{ background: {BORDO_KOYU}; border-color: {BORDO_KOYU}; color: #fff; }}
.stButton button[kind="secondary"], .stDownloadButton button {{ background: transparent; border: 1px solid #b9a69f; color: {MUREKKEP}; }}
.stButton button[kind="secondary"]:hover, .stDownloadButton button:hover {{ border-color: {BORDO}; color: {BORDO}; }}

/* Kartlar ve fotoğraflar */
div[data-testid="stVerticalBlockBorderWrapper"] {{ background: {YUZEY}; border-radius: 20px; border-color: {CIZGI}; }}
div[data-testid="stImage"] {{ background: #fff; padding: 8px; border: 1px solid {CIZGI}; border-radius: 16px; }}
div[data-testid="stImage"] img {{ border-radius: 10px; }}
div[data-testid="stCameraInput"] video, div[data-testid="stCameraInput"] img {{ border-radius: 14px; }}
div[data-testid="stExpander"] details {{ border-radius: 14px; border-color: {CIZGI}; background: {YUZEY}; }}
div[data-testid="stForm"] {{ border: none; padding: 0; }}
.stTextInput input {{ border-radius: 12px; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 1.6rem; border-bottom: 1px solid {CIZGI}; }}
.stTabs [data-baseweb="tab"] p {{ font-weight: 500; font-size: 1rem; letter-spacing: 0.04em; }}
.stTabs [aria-selected="true"] p {{ color: {BORDO}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {BORDO}; height: 2px; }}

/* Sayfa başlığı */
.baslik {{ display: flex; align-items: center; gap: 1rem; flex-wrap: wrap; background: {YUZEY}; border: 1px solid {CIZGI};
           border-radius: 20px; padding: 1rem 1.3rem; margin: 0 0 1.2rem 0; }}
.baslik .ikon {{ width: 50px; height: 50px; border-radius: 50%; background: {BORDO}; color: #fbf3ec;
                 display: flex; align-items: center; justify-content: center; font-size: 26px; flex: none; }}
.baslik .ad {{ font-size: 1.5rem; font-weight: 400; line-height: 1.15; letter-spacing: 0.05em; color: {MUREKKEP}; }}
.baslik .ac {{ color: {GRI}; font-size: 0.95rem; margin-top: 0.15rem; }}
.rozetler {{ margin-left: auto; display: flex; gap: 0.45rem; flex-wrap: wrap; justify-content: flex-end; }}
.rozet {{ font-size: 0.8rem; font-weight: 500; padding: 4px 12px; border-radius: 999px; white-space: nowrap; }}
.rozet.yesil {{ background: #e3f3ec; color: #12694c; }} .rozet.mavi {{ background: #f3e1e3; color: {BORDO}; }}
.rozet.sari {{ background: #f7ecd6; color: #7a5410; }} .rozet.gri {{ background: #ece5df; color: #5e504b; }}
.rozet.kirmizi {{ background: {KIRMIZI}; color: #fff; }}
.rozet.yesil::before, .rozet.kirmizi::before {{ content: ""; display: inline-block; width: 7px; height: 7px; border-radius: 50%;
    background: currentColor; margin-right: 6px; vertical-align: 1px; }}

.kart-baslik {{ font-size: 1.02rem; font-weight: 500; letter-spacing: 0.06em; color: {MUREKKEP}; margin: 0.1rem 0 0.8rem 0; }}
.kart-baslik small {{ font-weight: 400; letter-spacing: 0; text-transform: none; color: {GRI}; font-size: 0.85rem; margin-left: 0.5rem; }}

/* Ölçüm kartı */
.kpi {{ background: {YUZEY}; border: 1px solid {CIZGI}; border-radius: 20px; padding: 1rem 1.2rem 0.9rem; height: 100%;
        position: relative; overflow: hidden; }}
.kpi::before {{ content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 6px; background: var(--renk, {BORDO}); }}
.kpi .etiket {{ color: {GRI}; font-size: 0.82rem; letter-spacing: 0.06em; }}
.kpi .deger {{ font-size: 1.8rem; font-weight: 500; line-height: 1.2; color: {MUREKKEP}; margin-top: 0.15rem; font-variant-numeric: tabular-nums; }}
.kpi .alt {{ color: {GRI}; font-size: 0.86rem; margin-top: 0.15rem; }}

/* Olasılık çubukları */
.cubuk-satir {{ display: grid; grid-template-columns: 5.4rem 1fr 3.6rem; align-items: center; gap: 0.7rem; margin: 0.45rem 0; font-size: 0.93rem; }}
.cubuk-satir .ad {{ color: {MUREKKEP}; }}
.cubuk-satir .cubuk {{ height: 12px; background: #efe6de; border-radius: 6px; overflow: hidden; }}
.cubuk-satir .dolu {{ height: 100%; border-radius: 6px; }}
.cubuk-satir .yuzde {{ text-align: center; font-variant-numeric: tabular-nums; color: #fff; font-weight: 500; font-size: 0.8rem; border-radius: 999px; padding: 2px 0; }}
.cubuk-satir.ilk .ad {{ font-weight: 600; }}

/* Yüz sonucu */
.karar {{ display: flex; align-items: baseline; gap: 0.8rem; flex-wrap: wrap; margin-bottom: 0.6rem; }}
.karar .duygu {{ font-size: 2rem; font-weight: 500; line-height: 1; letter-spacing: 0.03em; }}
.karar .oran {{ font-size: 1.05rem; color: {GRI}; font-variant-numeric: tabular-nums; }}
.karar .yas {{ margin-left: auto; font-size: 0.85rem; font-weight: 500; background: #f3e1e3; color: {BORDO}; padding: 4px 12px; border-radius: 999px; }}
.renk-kare {{ display: inline-block; width: 0.75em; height: 0.75em; border-radius: 50%; margin-right: 0.45em; vertical-align: 0.02em; }}
.ozet {{ background: {YUZEY}; border: 1px solid {CIZGI}; border-radius: 16px; padding: 0.7rem 1.1rem; margin-bottom: 1rem; }}
.ozet b {{ font-size: 1.08rem; font-weight: 600; }}
.ozet span {{ color: {GRI}; display: block; }}

/* Ana sayfa: kahraman alanı */
.kahraman {{ display: grid; grid-template-columns: 1.25fr 1fr; background: {YUZEY}; border: 1px solid {CIZGI}; border-radius: 26px; overflow: hidden; }}
.kahraman .sol {{ background: {BORDO}; color: #fbf3ec; padding: 2.4rem 2.6rem 2.2rem; border-radius: 0 260px 260px 0; }}
.kahraman .ust {{ font-size: 0.78rem; letter-spacing: 0.16em; opacity: .85; }}
.kahraman h1 {{ color: #fbf3ec; font-weight: 300; font-size: clamp(2rem, 3.6vw, 3.1rem); line-height: 1.08;
               letter-spacing: 0.02em; margin: 0.7rem 0 1rem; padding: 0; }}
.kahraman h1 i {{ font-weight: 300; }}
.kahraman p {{ color: #f1dcd6; font-size: 1.05rem; line-height: 1.55; max-width: 34ch; margin: 0; }}
.kahraman .sag {{ display: flex; align-items: center; justify-content: center; position: relative; padding: 1.5rem; min-height: 300px; }}
.duygu-hap {{ position: absolute; font-size: 0.82rem; font-weight: 500; color: #fff; padding: 4px 12px; border-radius: 999px; }}
.ozellikler {{ display: grid; grid-template-columns: repeat(3, 1fr); background: {YUZEY}; border: 1px solid {CIZGI}; border-radius: 20px; margin: 1rem 0; }}
.ozellikler div {{ display: flex; gap: 0.8rem; align-items: center; padding: 1rem 1.3rem; border-right: 1px solid {CIZGI}; }}
.ozellikler div:last-child {{ border-right: none; }}
.ozellikler .ms {{ font-size: 28px; color: {BORDO}; }}
.ozellikler b {{ display: block; font-weight: 500; font-size: 0.86rem; letter-spacing: 0.08em; }}
.ozellikler span {{ color: {GRI}; font-size: 0.88rem; }}
.adimlar {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 0.8rem; counter-reset: adim; margin: 0.2rem 0; }}
.adimlar div {{ counter-increment: adim; background: #fff; border: 1px solid {CIZGI}; border-radius: 16px; padding: 0.9rem 1rem; }}
.adimlar div::before {{ content: counter(adim); display: inline-flex; align-items: center; justify-content: center;
    width: 30px; height: 30px; border-radius: 50%; background: {BORDO}; color: #fff; font-weight: 500; margin-bottom: 0.5rem; }}
.adimlar b {{ display: block; font-size: 0.97rem; font-weight: 500; }}
.adimlar span {{ color: {GRI}; font-size: 0.86rem; }}

/* Tablolar ve şerit */
.tablo {{ width: 100%; border-collapse: collapse; font-size: 0.92rem; }}
.tablo th {{ text-align: left; color: {GRI}; font-weight: 500; font-size: 0.8rem; letter-spacing: 0.05em;
             padding: 0.55rem 0.7rem; border-bottom: 1px solid {CIZGI}; }}
.tablo td {{ padding: 0.55rem 0.7rem; border-bottom: 1px solid #efe7df; font-variant-numeric: tabular-nums; }}
.etiket-hap {{ display: inline-block; color: #fff; font-weight: 500; font-size: 0.8rem; padding: 2px 11px; border-radius: 999px; }}
.serit {{ display: flex; gap: 0.5rem; flex-wrap: wrap; margin: 0.2rem 0 0.4rem 0; }}
.serit div {{ flex: 1 1 120px; max-width: 180px; border-radius: 16px; padding: 0.6rem 0.8rem; color: #fff; }}
.serit small {{ display: block; opacity: .9; font-size: 0.78rem; }}
.serit b {{ display: block; font-size: 1.05rem; font-weight: 600; margin: 0.1rem 0; }}
.serit span {{ font-size: 0.82rem; }}

/* Mağaza raporu */
.bulgu {{ border: 1px solid {CIZGI}; border-left: 5px solid var(--renk, {BORDO}); background: {YUZEY}; border-radius: 0 16px 16px 0; padding: 0.75rem 1rem; margin: 0 0 0.7rem 0; }}
.bulgu b {{ display: block; font-size: 1rem; font-weight: 600; margin-bottom: 0.15rem; }}
.bulgu span {{ color: {GRI}; font-size: 0.93rem; }}
.oneri {{ display: grid; grid-template-columns: 2.4rem 1fr; gap: 0 0.7rem; padding: 0.8rem 0; border-top: 1px solid {CIZGI}; }}
.oneri .no {{ width: 2rem; height: 2rem; border-radius: 50%; background: {BORDO}; color: #fff; display: flex; align-items: center; justify-content: center; }}
.oneri b {{ display: block; font-weight: 600; }}
.oneri span {{ color: {GRI}; font-size: 0.93rem; }}
.simulasyon {{ background: #f7ecd6; border-radius: 14px; padding: 0.6rem 1rem; font-size: 0.93rem; margin-bottom: 1.2rem; color: #6b4a0e; }}
.bos {{ border: 1.5px dashed #cdbdb3; border-radius: 20px; padding: 2.6rem 1.5rem; text-align: center; color: {GRI}; background: {YUZEY}; }}
.bos b {{ display: block; color: {MUREKKEP}; font-size: 1.08rem; font-weight: 500; margin-bottom: 0.3rem; }}

/* Kenar çubuğu üstü ve altı */
.marka-kutu {{ display: flex; align-items: center; gap: 0.7rem; margin: 0 0 1.1rem 0; padding-bottom: 1rem; border-bottom: 1px solid {CIZGI}; }}
.marka {{ font-size: 1.15rem; font-weight: 500; letter-spacing: 0.12em; color: {MUREKKEP}; line-height: 1.1; }}
.marka-alt {{ color: {GRI}; font-size: 0.8rem; margin-top: 0.15rem; }}
.kayit-sayac {{ font-size: 0.9rem; color: {GRI}; }}
.kayit-sayac b {{ font-size: 1.5rem; color: {BORDO}; display: block; font-variant-numeric: tabular-nums; font-weight: 500; }}
.model-durum {{ font-size: 0.86rem; color: #7a5410; margin: 0.4rem 0 0.9rem; }}
.model-durum::before {{ content: ""; display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: {ALTIN}; margin-right: 0.45rem; vertical-align: 1px; }}
.model-durum.hazir {{ color: #12694c; }}
.model-durum.hazir::before {{ background: #1f9d74; }}
.gizlilik {{ font-size: 0.8rem; color: {GRI}; line-height: 1.45; margin-top: 1rem; border-top: 1px solid {CIZGI}; padding-top: 0.8rem; }}
.kullanici {{ display: flex; align-items: center; gap: 0.6rem; margin: 1rem 0 0.5rem; padding-top: 0.9rem; border-top: 1px solid {CIZGI}; }}
.kullanici .ms {{ font-size: 22px; width: 38px; height: 38px; border-radius: 50%; background: #f3e1e3; color: {BORDO};
                  display: flex; align-items: center; justify-content: center; }}
.kullanici b {{ display: block; font-weight: 500; }}
.kullanici span {{ color: {GRI}; font-size: 0.8rem; }}

.adim-baslik {{ display: flex; align-items: center; gap: 0.7rem; margin: 1.8rem 0 0.7rem 0; }}
.adim-baslik .no {{ width: 2rem; height: 2rem; border-radius: 50%; background: {BORDO}; color: #fff; display: inline-flex; align-items: center; justify-content: center; }}
.adim-baslik .ad {{ font-size: 1.1rem; font-weight: 500; letter-spacing: 0.04em; }}

/* Giriş ekranı */
.giris-sol {{ background: {BORDO}; color: #fbf3ec; border-radius: 26px; padding: 2.4rem 2.4rem 2rem; min-height: 470px;
              display: flex; flex-direction: column; justify-content: space-between; }}
.giris-sol .marka {{ color: #fbf3ec; }}
.giris-sol h1 {{ color: #fbf3ec; font-weight: 300; font-size: 2.5rem; line-height: 1.08; letter-spacing: 0.02em; margin: 1.6rem 0 0.8rem; padding: 0; }}
.giris-sol p {{ color: #f1dcd6; font-size: 1.02rem; line-height: 1.55; max-width: 34ch; }}
.giris-sol ul {{ list-style: none; padding: 0; margin: 1rem 0 0; color: #f1dcd6; font-size: 0.93rem; }}
.giris-sol li {{ padding: 0.35rem 0; border-top: 1px solid rgba(251, 243, 236, .18); }}
.giris-baslik {{ font-size: 1.6rem; font-weight: 400; letter-spacing: 0.06em; margin: 1.6rem 0 0.2rem; }}
.giris-ac {{ color: {GRI}; margin-bottom: 1.2rem; }}

@media (max-width: 900px) {{
    .adimlar, .ozellikler {{ grid-template-columns: 1fr; }}
    .kahraman {{ grid-template-columns: 1fr; }}
    .kahraman .sol {{ border-radius: 0 0 120px 0; }}
    .karar .yas {{ margin-left: 0; }}
    .rozetler {{ margin-left: 0; justify-content: flex-start; }}
}}
</style>
""", unsafe_allow_html=True)


# =====================================================================
# MODELLER
# =====================================================================
# Colab ile bilgisayardaki Keras sürümleri farklı olabildiği için modeli load_model ile değil,
# mimariyi burada kurup sadece ağırlıkları okuyarak yüklüyoruz.

def cnn_olustur(sinif_sayisi):
    """Eğitimdeki mimarinin aynısı (veri artırma katmanları hariç, onlar sadece eğitimde çalışır)."""
    from tensorflow.keras import layers, models  # TensorFlow yalnızca model gerektiğinde yüklenir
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
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import MobileNetV2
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
    """Bir modeli (duygu ya da yaş) yükler ve tahmin yapar. v3/v2 dosyaları (npz + json) varsa onları,
    yoksa v1 (.h5) modelini kullanır."""

    def __init__(self, ad, eski_dosya, eski_siniflar, eski_basari, surum="v2"):
        npz, bilgi_dosya = f"{ad}_{surum}_agirliklar.npz", f"{ad}_{surum}_bilgi.json"
        if surum != "v1" and os.path.exists(npz) and os.path.exists(bilgi_dosya):
            with open(bilgi_dosya, encoding="utf-8") as f:
                self.bilgi = json.load(f)
            self.surum = surum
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
        self.onek = f"{ad}_{self.surum}" if self.surum != "v1" else ad
        # Derlenmiş grafik: her çağrıda Python üzerinden adım adım çalışmaktan çok daha hızlı.
        # Girdi şekli sabit verildiği için 1 ya da 2 görüntülük çağrılarda yeniden derlenmez.
        import tensorflow as tf
        sekil = (48, 48, 1) if self.surum == "v1" else (self.boyut, self.boyut, 3)
        self._hizli = tf.function(lambda x: self.model(x, training=False),
                                  input_signature=[tf.TensorSpec([None, *sekil], tf.float32)])

    def girdi(self, gri_kesit, rgb_kesit):
        if self.surum == "v1":
            return yuz_hazirla(gri_kesit)
        if self.renkli:
            x = _boyutlandir(rgb_kesit, self.boyut)
        else:
            x = _boyutlandir(cv2.equalizeHist(gri_kesit), self.boyut)
            x = np.repeat(x[..., None], 3, axis=-1)
        return x.astype("float32")[None]  # 0-255 aralığında; ölçekleme modelin içinde

    def tahmin(self, gri_kesit, rgb_kesit, tta=True):
        """tta=True: yüzün kendisi + aynalanmış hali birlikte tahmin edilir, olasılıkların ortalaması
        alınır (test-time augmentation, daha kararlı). Canlı kamerada hız için tek tahmin yapılır."""
        x = self.girdi(gri_kesit, rgb_kesit)
        if tta:
            x = np.concatenate([x, x[:, :, ::-1]])
        return self._hizli(x.astype("float32")).numpy().mean(axis=0)

    def isin(self):
        """İlk tahmin yavaş olur (grafik derlenir); bunu açılışta bir kez boş görüntüyle yapıyoruz."""
        gri = np.zeros((64, 64), dtype="uint8")
        rgb = np.zeros((64, 64, 3), dtype="uint8")
        self.tahmin(gri, rgb, tta=False)


def modelleri_kur(surum):
    """İstenen sürümün duygu ve yaş modellerini kurar, ağırlıkları yükler ve bir kez ısıtır."""
    duygu = Tahminci("duygu", "duygu_model.h5", DUYGULAR, ESKI_BASARI["duygu"], surum=surum)
    yas = Tahminci("yas", "yas_model.h5", ESKI_YAS_GRUPLARI, ESKI_BASARI["yas"], surum=surum)
    duygu.isin()
    yas.isin()
    return duygu, yas


@st.cache_resource
def _model_durumu():
    """Modellerin yüklenip yüklenmediğini bütün oturumlar için tutar."""
    return {"hazir": False}


MODEL_DURUMU = _model_durumu()


@st.cache_resource(show_spinner=False)
def modelleri_hazirla(surum):
    """Modelleri sunucu başına bir kez kurar; sonuç bütün sayfalar ve oturumlar tarafından paylaşılır.
    Keras modelleri ayrı bir iş parçacığında kurulamadığı için yükleme sayfanın kendi akışında yapılır:
    sayfa çizildikten SONRA çağrılır, böylece kullanıcı beklemeden ekranı görür."""
    sonuc = modelleri_kur(surum)
    MODEL_DURUMU["hazir"] = True
    return sonuc


@st.cache_resource
def haar_yukle():
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def surum_var(surum):
    return all(os.path.exists(f"{ad}_{surum}_agirliklar.npz") and os.path.exists(f"{ad}_{surum}_bilgi.json")
               for ad in ("duygu", "yas"))


def surum_bilgisi(surum):
    """Bir sürümün duygu ve yaş bilgi dosyalarını (modeli yüklemeden) okur."""
    bilgiler = {}
    for ad in ("duygu", "yas"):
        with open(f"{ad}_{surum}_bilgi.json", encoding="utf-8") as f:
            bilgiler[ad] = json.load(f)
    return bilgiler


# En yeni sürüm varsayılan; yalnızca dosyaları klasörde olan sürümler listelenir
SURUMLER = [v for v in ("v3", "v2") if surum_var(v)] + ["v1"]
yuz_tespit = haar_yukle()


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
                            "canli_kaydet": True, "ayna": True, "lab_cekim": None, "lab_yukleme": None, "lab_secim": "cekim", "canli_aralik": 5, "yukleme_gunluk": [], "cekim_gunluk": [],
                            "tespit": TESPIT_SECENEKLERI[0], "esik": 0.8,
                            "noktalar": True, "hizala": True}.items():
    if anahtar not in ss:
        ss[anahtar] = varsayilan
if ss.tespit not in TESPIT_SECENEKLERI:
    ss.tespit = TESPIT_SECENEKLERI[0]
ss.surum = SURUMLER[0]  # uygulama her zaman en iyi (en yeni) sürümü kullanır
if ss.mod not in SAYFALAR:  # eski sürümden kalan sayfa adı varsa ana sayfaya dön
    ss.mod = SAYFALAR[0]

class ModelOzeti:
    """Bir modelin sınıfları, başarısı ve dosya adları; TensorFlow'u yüklemeden bilgi dosyasından okunur."""

    def __init__(self, ad, surum):
        bilgi_dosya = f"{ad}_{surum}_bilgi.json"
        if surum != "v1" and os.path.exists(bilgi_dosya):
            with open(bilgi_dosya, encoding="utf-8") as f:
                self.bilgi = json.load(f)
            self.surum, self.siniflar = surum, self.bilgi["siniflar"]
            self.basari, self.onek = self.bilgi.get("test_dogrulugu"), f"{ad}_{surum}"
        else:
            self.surum, self.onek = "v1", ad
            self.siniflar = DUYGULAR if ad == "duygu" else ESKI_YAS_GRUPLARI
            self.basari = ESKI_BASARI[ad]
            self.bilgi = {"mimari": "Kendi CNN'imiz", "boyut": 48, "renk": "gri"}


def modeller():
    """Duygu ve yaş modellerini döndürür. Henüz yüklenmediyse yüklenirken bekleme yazısı gösterir."""
    if MODEL_DURUMU["hazir"]:
        return modelleri_hazirla(ss.surum)
    with st.spinner("Modeller hazırlanıyor, bu yalnızca uygulama ilk açıldığında olur..."):
        return modelleri_hazirla(ss.surum)


duygu_ozeti, yas_ozeti = ModelOzeti("duygu", ss.surum), ModelOzeti("yas", ss.surum)
YAS_GRUPLARI = yas_ozeti.siniflar
MODEL_BASARI = {"duygu": f"%{duygu_ozeti.basari}", "yas": f"%{yas_ozeti.basari}"}


def git(sayfa):
    ss.mod = sayfa


def laba_git(kaynak):
    ss.lab_secim = kaynak
    ss.mod = "Ön işleme laboratuvarı"


def yeni_cekim():
    ss.cekim = None
    ss.cam_key += 1


def yeni_yukleme():
    ss.yukleme = None
    ss.yukle_key += 1


def canli_ayarla(durum):
    if durum:  # her Başlat yeni bir canlı izleme oturumu; canlı kamera raporu oturumları ayrı gösterir
        ss.canli_oturum = ss.get("canli_oturum", 0) + 1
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
    cekim = oturum = None
    if kaynak == "Anlık" and sonuclar:  # anlık çekimlerin ayrı raporu için her çekime bir numara
        ss.cekim_sayac = ss.get("cekim_sayac", 0) + 1
        cekim = ss.cekim_sayac
    if kaynak == "Canlı":  # canlı kamera raporu için hangi izleme oturumunda kaydedildiği
        oturum = ss.get("canli_oturum", 1)
    for s in sonuclar:
        ss.kayitlar.append({"zaman": zaman, "kaynak": kaynak, "duygu": s["duygu"],
                            "yas_grubu": s["yas_grubu"], "guven": round(s["guven"], 2), "cekim": cekim, "oturum": oturum,
                            "olasiliklar": [round(float(p), 4) for p in s["olasiliklar"]]})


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


KALEM = (233, 176, 74)  # altın: yüz noktaları ve seçili yüz


def noktalari_ciz(goruntu, noktalar, kalinlik):
    r = max(2, kalinlik)
    for (px, py) in noktalar:
        cv2.circle(goruntu, (int(px), int(py)), r + 1, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(goruntu, (int(px), int(py)), r, KALEM, -1, cv2.LINE_AA)


def odak_koseleri(goruntu, x, y, w, h, renk, kalinlik):
    """Tam dikdörtgen yerine fotoğraf makinesinin odak köşeleri gibi dört köşe çizer."""
    L = max(12, int(min(w, h) * 0.22))
    for cx, cy, dx, dy in [(x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)]:
        cv2.line(goruntu, (cx, cy), (cx + dx * L, cy), renk, kalinlik, cv2.LINE_AA)
        cv2.line(goruntu, (cx, cy), (cx, cy + dy * L), renk, kalinlik, cv2.LINE_AA)


def sonuclari_ciz(rgb, sonuclar):
    """Sonuçları (odak köşeleri, yüz noktaları, etiket) görüntünün bir kopyasına çizer."""
    goruntu = rgb.copy()
    H, W = goruntu.shape[:2]
    kalinlik = max(2, round(min(H, W) / 220))
    yazi_boyu = max(0.5, min(H, W) / 800)
    for s in sonuclar:
        di = DUYGULAR.index(s["duygu"])
        renk = hex_rgb(DUYGU_RENK[s["duygu"]])
        x, y, w, h = s["kare"]
        odak_koseleri(goruntu, x, y, w, h, renk, kalinlik + 1)
        if ss.noktalar and s["noktalar"] is not None:
            noktalari_ciz(goruntu, s["noktalar"], kalinlik)
        etiket = f"{DUYGU_ASCII[di]} {s['guven'] * 100:.0f}%   {s['yas_grubu']}"
        (tw, th), bl = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, yazi_boyu, max(1, kalinlik - 1))
        ust = max(y - th - bl - 14, 0)
        cv2.rectangle(goruntu, (x, ust), (x + tw + 14, ust + th + bl + 10), renk, -1)
        cv2.putText(goruntu, etiket, (x + 7, ust + th + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    yazi_boyu, (255, 255, 255), max(1, kalinlik - 1), cv2.LINE_AA)
    return goruntu


def analiz_et(rgb, kaydet=True, kaynak="", tta=True, gunluk=None, yaz=None):
    """RGB görüntüdeki yüzleri bulur, duygu ve yaş grubunu tahmin eder, sonucu çizer.
    gunluk: verilirse yapılan her adım (ad, sonuç, süre) bu listeye eklenir.
    yaz: verilirse her adım bittiğinde ekrana yazdırılır (ör. st.status içinde)."""
    def adim_kaydet(ad, sonuc, t0):
        sure = time.perf_counter() - t0
        if gunluk is not None:
            gunluk.append({"Adım": ad, "Sonuç": sonuc, "Süre (sn)": round(sure, 3)})
        if yaz is not None:
            yaz(f"**{ad}:** {sonuc}")

    duygu_model, yas_model = modeller()
    sonuclar = []
    t0 = time.perf_counter()
    yuzler = yuz_bul(rgb)
    adim_kaydet(f"Yüz tespiti ({ss.tespit})", f"{len(yuzler)} yüz bulundu" if yuzler else "yüz bulunamadı", t0)
    for no, yuz in enumerate(yuzler, 1):
        t0 = time.perf_counter()
        k = yuz_kesitleri(rgb, yuz)
        if k["gri_yuz"].size == 0:
            continue
        adim_kaydet(f"Yüz {no}: hizalama ve kırpma",
                    f"{abs(k['aci']):.0f}° döndürüldü" if abs(k["aci"]) >= 3 else "eğim yok, döndürülmedi", t0)
        t0 = time.perf_counter()
        d_ol = duygu_model.tahmin(k["gri_yuz"], k["rgb_yuz"], tta=tta)
        di = int(np.argmax(d_ol))
        adim_kaydet(f"Yüz {no}: duygu tahmini", f"{DUYGULAR[di]} ({d_ol[di] * 100:.0f}%)", t0)
        t0 = time.perf_counter()
        y_ol = yas_model.tahmin(k["gri_yuz"], k["rgb_pay"], tta=tta)
        yi = int(np.argmax(y_ol))
        adim_kaydet(f"Yüz {no}: yaş grubu tahmini", f"{YAS_GRUPLARI[yi]} yaş ({y_ol[yi] * 100:.0f}%)", t0)
        sonuclar.append({"duygu": DUYGULAR[di], "yas_grubu": YAS_GRUPLARI[yi], "guven": float(d_ol[di]),
                         "olasiliklar": d_ol, "yas_olasiliklar": y_ol, "kesit": k["rgb_pay"].copy(),
                         "skor": yuz["skor"], "aci": k["aci"], "kare": k["kare"], "noktalar": yuz["noktalar"]})

    if kaydet and sonuclar:
        kayit_ekle(sonuclar, kaynak)
    return sonuclari_ciz(rgb, sonuclar), sonuclar


# =====================================================================
# ARAYÜZ PARÇALARI
# =====================================================================
def sayfa_basligi(ad, aciklama, ikon=None):
    """Sayfa başlığı kartı. Sağdaki rozetler uygulamanın o anki gerçek durumunu gösterir."""
    ikon = ikon or SAYFA_IKON.get(ss.mod, "dashboard")
    hazir = MODEL_DURUMU["hazir"]
    bugun = datetime.now()
    rozetler = []
    if ss.canli:
        rozetler.append('<span class="rozet kirmizi">Kamera açık</span>')
    rozetler.append('<span class="rozet yesil">Modeller hazır</span>' if hazir
                    else '<span class="rozet sari">Modeller yükleniyor</span>')
    rozetler.append(f'<span class="rozet mavi">Model: {ss.surum} MobileNetV2</span>' if ss.surum != "v1"
                    else '<span class="rozet mavi">Model: v1 CNN</span>')
    rozetler.append(f'<span class="rozet sari">Yüz tespiti: {"YuNet" if ss.tespit == TESPIT_YUNET else "Haar"}</span>')
    rozetler.append(f'<span class="rozet gri">{bugun.day} {AYLAR[bugun.month - 1]} {bugun.year}</span>')
    st.markdown(f'<div class="baslik"><div class="ikon"><span class="ms">{ikon}</span></div>'
                f'<div><div class="ad">{ad}</div><div class="ac">{aciklama}</div></div>'
                f'<div class="rozetler">{"".join(rozetler)}</div></div>', unsafe_allow_html=True)


def kart_basligi(metin, alt=""):
    st.markdown(f'<div class="kart-baslik">{metin}{f"<small>{alt}</small>" if alt else ""}</div>',
                unsafe_allow_html=True)


def kpi_satiri(kartlar):
    """kartlar: (etiket, değer, alt yazı, renk) dörtlüleri; yan yana ölçüm kartları."""
    for sutun, k in zip(st.columns(len(kartlar), gap="medium"), kartlar):
        sutun.markdown(kpi(*k), unsafe_allow_html=True)


def kayit_tablosu(kayitlar, adet=8):
    """Son kayıtları duygu rozetleriyle tablo olarak gösterir (en yeni en üstte)."""
    satirlar = ""
    for k in list(reversed(kayitlar))[:adet]:
        satirlar += (f'<tr><td>{k["zaman"][11:19]}</td><td>{k["kaynak"]}</td>'
                     f'<td><span class="etiket-hap" style="background:{DUYGU_RENK[k["duygu"]]}">{k["duygu"]}</span></td>'
                     f'<td>{k["yas_grubu"]}</td><td>{yuzde(k["guven"])}</td></tr>')
    st.markdown('<table class="tablo"><tr><th>Saat</th><th>Kaynak</th><th>Duygu</th><th>Yaş grubu</th>'
                f'<th>Güven</th></tr>{satirlar}</table>', unsafe_allow_html=True)


def renk_kare(renk):
    return f'<span class="renk-kare" style="background:{renk}"></span>'


def cubuklar_html(olasiliklar, isimler, renkler):
    sira = np.argsort(olasiliklar)[::-1]
    satirlar = ""
    for j, i in enumerate(sira):
        yuzde = float(olasiliklar[i]) * 100
        satirlar += (f'<div class="cubuk-satir{" ilk" if j == 0 else ""}"><span class="ad">{isimler[i]}</span>'
                     f'<div class="cubuk"><div class="dolu" style="width:{yuzde:.1f}%;background:{renkler[i]}"></div></div>'
                     f'<span class="yuzde" style="background:{renkler[i]}">%{yuzde:.0f}</span></div>')
    return satirlar


def duygu_cubuklari(olasiliklar):
    return cubuklar_html(olasiliklar, DUYGULAR, [DUYGU_RENK[d] for d in DUYGULAR])


def yas_cubuklari(olasiliklar):
    return cubuklar_html(olasiliklar, YAS_GRUPLARI, YAS_RENK[:len(YAS_GRUPLARI)])


def karar_html(duygu, guven, yas_grubu):
    return (f'<div class="karar"><span class="duygu" style="color:{DUYGU_RENK[duygu]}">{duygu}</span>'
            f'<span class="oran">{guven * 100:.0f}%</span><span class="yas">{yas_grubu} yaş</span></div>')


def yuz_karti(no, s):
    with st.container(border=True):
        sol, sag = st.columns([1, 2.6], gap="medium")
        sol.image(s["kesit"], width="stretch", caption=f"Yüz {no}")
        sag.markdown(karar_html(s["duygu"], s["guven"], s["yas_grubu"]) + duygu_cubuklari(s["olasiliklar"]),
                     unsafe_allow_html=True)
        bilgi = []
        if s.get("skor") is not None:
            bilgi.append(f"Tespit güveni {s['skor'] * 100:.0f}%")
        if s.get("aci") and abs(s["aci"]) >= 3:
            bilgi.append(f"{abs(s['aci']):.0f}° döndürülerek hizalandı")
        if bilgi:
            sag.caption(", ".join(bilgi))
        with sag.expander("Yaş grubu olasılıkları"):
            st.markdown(yas_cubuklari(s["yas_olasiliklar"]), unsafe_allow_html=True)


def sonuc_ekrani(goruntu, sonuclar, gunluk=None):
    sol, sag = st.columns([3, 2], gap="large")
    sol.image(goruntu, channels="RGB", width="stretch")
    if gunluk:
        toplam = sum(a["Süre (sn)"] for a in gunluk)
        with sol.expander(f"İnceleme adımları: {len(gunluk)} adım, toplam {toplam:.2f} saniye".replace(".", ",")):
            st.dataframe(pd.DataFrame(gunluk), hide_index=True)
    with sag:
        if not sonuclar:
            bos_durum("Yüz bulunamadı",
                      "Yüzün kameraya dönük ve iyi aydınlatılmış olduğu bir görüntü deneyin. "
                      "Sol menüdeki tespit ayarlarından güven eşiğini düşürmek de işe yarayabilir.")
            return
        sayac = pd.Series([s["duygu"] for s in sonuclar]).value_counts()
        kisi = "1 yüz bulundu" if len(sonuclar) == 1 else f"{len(sonuclar)} yüz bulundu"
        st.markdown(f'<div class="ozet"><b>{kisi}</b><span>En sık görülen duygu: '
                    f'{renk_kare(DUYGU_RENK[sayac.index[0]])}{sayac.index[0]}</span></div>', unsafe_allow_html=True)
        for i, s in enumerate(sonuclar, 1):
            yuz_karti(i, s)


def kpi(etiket, deger, alt="", renk=BORDO):
    return (f'<div class="kpi" style="--renk:{renk}"><div class="etiket">{etiket}</div>'
            f'<div class="deger">{deger}</div><div class="alt">{alt}</div></div>')


def bos_durum(ad, aciklama):
    st.markdown(f'<div class="bos"><b>{ad}</b>{aciklama}</div>', unsafe_allow_html=True)


def grafik(ch, yukseklik=280):
    """Altair grafiklerine uygulamanın yazı tipi ve renklerini verir."""
    return (ch.properties(height=yukseklik, width="container")
            .configure(background="transparent", font="Jost")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=GRI, titleColor=GRI, gridColor="#ece3da", domainColor=CIZGI,
                            tickColor=CIZGI, labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
            .configure_legend(labelColor=MUREKKEP, titleColor=GRI, labelFontSize=12))


def ciz(ch, yukseklik=280):
    st.altair_chart(grafik(ch, yukseklik), theme=None)


# =====================================================================
# MAĞAZA ANALİZİ (duygu ve satın alma ilişkisi)
# =====================================================================
OLUMSUZ = ["Kızgın", "İğrenme", "Korku", "Üzgün"]
MIN_GRUP = 5  # bir oranı yorumlamak için gereken en az ziyaret sayısı


@st.cache_data
def ornek_magaza_gunu(yas_gruplari, n=600, tohum=4):
    """Sistemin bir mağazada nasıl kullanılacağını göstermek için VARSAYIMLARLA üretilen bir gün.
    Gerçek satış verisi değildir. Varsayımlar:
      - mağaza 10:00-22:00 açık, öğle (13:00) ve akşam (18:00-20:00) kalabalık
      - kalabalık saatlerde kızgın ve üzgün müşteri oranı artar
      - satın alma olasılığı duyguya ve yaş grubuna bağlıdır (mutlu en yüksek, kızgın en düşük)"""
    rng = np.random.default_rng(tohum)
    saatler = np.arange(10, 22)
    agirlik = np.array([3, 4, 6, 9, 7, 5, 5, 7, 10, 10, 7, 4], dtype=float)
    yas_olasilik = {"0-9": .04, "10-19": .12, "20-29": .30, "30-39": .24, "40-59": .21, "60+": .09}
    yas_carpan = {"0-9": .3, "10-19": .7, "20-29": 1.0, "30-39": 1.15, "40-59": 1.1, "60+": .9}
    p_yas = np.array([yas_olasilik.get(g, 1.0) for g in yas_gruplari], dtype=float)
    p_yas /= p_yas.sum()
    temel_duygu = {"Kızgın": .07, "İğrenme": .06, "Korku": .05, "Mutlu": .28, "Üzgün": .09, "Şaşkın": .09, "Nötr": .36}
    satin_olasilik = {"Mutlu": .52, "Şaşkın": .40, "Nötr": .31, "Korku": .17, "Üzgün": .16, "İğrenme": .11, "Kızgın": .09}

    satirlar = []
    for _ in range(n):
        saat = int(rng.choice(saatler, p=agirlik / agirlik.sum()))
        dakika = int(rng.integers(0, 60))
        p_d = dict(temel_duygu)
        if saat in (13, 18, 19):  # kalabalık: bekleme süresi uzar, gerginlik artar
            p_d["Kızgın"] += .07; p_d["Üzgün"] += .03; p_d["Nötr"] -= .06; p_d["Mutlu"] -= .04
        olasiliklar = np.array([p_d[d] for d in DUYGULAR]); olasiliklar /= olasiliklar.sum()
        duygu = DUYGULAR[int(rng.choice(len(DUYGULAR), p=olasiliklar))]
        yas = yas_gruplari[int(rng.choice(len(yas_gruplari), p=p_yas))]
        p_satin = min(.95, satin_olasilik[duygu] * yas_carpan.get(yas, 1.0))
        aldi = bool(rng.random() < p_satin)
        tutar = round(float(rng.gamma(4, 85) * (1.15 if duygu == "Mutlu" else 1.0)), 2) if aldi else 0.0
        satirlar.append({"zaman": f"2026-12-16 {saat:02d}:{dakika:02d}:00", "duygu": duygu,
                         "yas_grubu": yas, "satin_aldi": aldi, "tutar": tutar})
    return pd.DataFrame(satirlar).sort_values("zaman").reset_index(drop=True)


def yuzde(x):
    return f"%{x * 100:.0f}"


def sayi_tr(x, basamak=0):
    """Türkçe sayı yazımı: binlik ayırıcı nokta, ondalık ayırıcı virgül."""
    return f"{x:,.{basamak}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def magaza_tablolari(df):
    """Duygu, yaş grubu ve saate göre ziyaret sayısı ve satın alma oranı."""
    df = df.copy()
    df["satin_aldi"] = df["satin_aldi"].astype(bool)
    df["olumsuz"] = df["duygu"].isin(OLUMSUZ)
    df["saat"] = pd.to_datetime(df["zaman"]).dt.hour
    duygu = (df.groupby("duygu").agg(ziyaret=("satin_aldi", "size"), oran=("satin_aldi", "mean"))
             .reindex([d for d in DUYGULAR if d in set(df["duygu"])]))
    yas_sira = [g for g in YAS_GRUPLARI if g in set(df["yas_grubu"])] + \
               [g for g in sorted(set(df["yas_grubu"])) if g not in YAS_GRUPLARI]
    yas = df.groupby("yas_grubu").agg(ziyaret=("satin_aldi", "size"), oran=("satin_aldi", "mean")).reindex(yas_sira)
    saat = df.groupby("saat").agg(ziyaret=("satin_aldi", "size"), oran=("satin_aldi", "mean"),
                                  olumsuz=("olumsuz", "mean"))
    return df, duygu, yas, saat


def bulgular_ve_oneriler(df, duygu, yas, saat):
    """Verinin kendisinden otomatik bulgu ve öneri çıkarır. Yeterli veri olmayan gruplar yorumlanmaz."""
    bulgular, oneriler = [], []
    genel = df["satin_aldi"].mean()
    d = duygu[duygu["ziyaret"] >= MIN_GRUP]
    y = yas[yas["ziyaret"] >= MIN_GRUP]
    s = saat[saat["ziyaret"] >= MIN_GRUP]
    tutar_var = "tutar" in df and df["tutar"].sum() > 0
    sepet = df.loc[df["satin_aldi"], "tutar"].mean() if tutar_var else None

    if len(d) >= 2:
        iyi, kotu = d["oran"].idxmax(), d["oran"].idxmin()
        kat = d.loc[iyi, "oran"] / d.loc[kotu, "oran"] if d.loc[kotu, "oran"] > 0 else None
        bulgular.append((f"{iyi} müşteriler en çok alışveriş yapan grup",
                         f"{iyi} müşterilerde satın alma oranı {yuzde(d.loc[iyi, 'oran'])}, {kotu.lower()} "
                         f"müşterilerde {yuzde(d.loc[kotu, 'oran'])}"
                         + (f". Aradaki fark {sayi_tr(kat, 1)} kat." if kat else "."), DUYGU_RENK[iyi]))

    olumsuz = df[df["olumsuz"]]
    if len(olumsuz) >= MIN_GRUP:
        bulgular.append(("Olumsuz duygu satışı düşürüyor",
                         f"Kızgın, üzgün, korkmuş ya da iğrenmiş görünen müşteri oranı {yuzde(df['olumsuz'].mean())}. "
                         f"Bu müşterilerde satın alma oranı {yuzde(olumsuz['satin_aldi'].mean())}, "
                         f"genel ortalama {yuzde(genel)}.", DUYGU_RENK["Kızgın"]))

    if len(s) >= 2:
        gergin = int(s["olumsuz"].idxmax())
        bulgular.append((f"En gergin saat {gergin:02d}:00-{gergin + 1:02d}:00",
                         f"Bu saatte {int(s.loc[gergin, 'ziyaret'])} ziyaretçi geldi. Olumsuz ifade oranı "
                         f"{yuzde(s.loc[gergin, 'olumsuz'])}, satın alma oranı {yuzde(s.loc[gergin, 'oran'])} "
                         f"(gün ortalaması {yuzde(genel)}).", ALTIN))
        if s.loc[gergin, "olumsuz"] > df["olumsuz"].mean():
            oneriler.append((f"{gergin:02d}:00-{gergin + 1:02d}:00 arasında kasaya ve reyona ek personel koyun",
                             "Gerginliğin en yüksek olduğu saatte bekleme süresini kısaltmak, olumsuz duyguyu ve "
                             "kaybedilen satışı doğrudan azaltır."))

    if len(y) >= 2:
        en_iyi_yas = y["oran"].idxmax()
        en_kalabalik = y["ziyaret"].idxmax()
        bulgular.append((f"{en_iyi_yas} yaş grubu en yüksek dönüşümü sağlıyor",
                         f"Bu grupta satın alma oranı {yuzde(y.loc[en_iyi_yas, 'oran'])}. En kalabalık grup "
                         f"{en_kalabalik} yaş: {int(y.loc[en_kalabalik, 'ziyaret'])} ziyaret, satın alma oranı "
                         f"{yuzde(y.loc[en_kalabalik, 'oran'])}.", YAS_RENK[min(3, len(YAS_RENK) - 1)]))
        oneriler.append((f"Kampanya ve vitrini {en_iyi_yas} yaş grubuna göre kurgulayın",
                         f"Ziyaretçi payı {yuzde(y.loc[en_iyi_yas, 'ziyaret'] / len(df))} ve satın alma oranı "
                         f"en yüksek grup."))
        if en_kalabalik != en_iyi_yas and y.loc[en_kalabalik, "oran"] < genel:
            oneriler.append((f"{en_kalabalik} yaş grubunu alışverişe dönüştürecek bir deneme alanı kurun",
                             "En kalabalık grup bu, ama ortalamanın altında satın alıyor. Ürün deneme, tadım ya da "
                             "danışman desteği bu farkı kapatabilir."))

    if "Şaşkın" in d.index and d.loc["Şaşkın", "oran"] > genel:
        oneriler.append(("Yeni ürün ve sürpriz sergilerini artırın",
                         f"Şaşkın görünen müşteriler ortalamanın üzerinde satın alıyor "
                         f"({yuzde(d.loc['Şaşkın', 'oran'])}). Dikkat çeken yeni ürünler alışverişe dönüşüyor."))

    if len(olumsuz) >= MIN_GRUP and "Nötr" in d.index:
        ek = len(olumsuz) * 0.5 * max(0.0, d.loc["Nötr", "oran"] - olumsuz["satin_aldi"].mean())
        if ek >= 1:
            ek_yazi = f"yaklaşık {ek:.0f} ek satış" + (f" ve {sayi_tr(ek * sepet)} TL ek ciro" if sepet else "")
            bulgular.append(("İyileştirme potansiyeli",
                             f"Olumsuz ifadeli müşterilerin yarısı nötr müşteriler kadar alışveriş yapsaydı "
                             f"bu veride {ek_yazi} elde edilirdi.", DUYGU_RENK["Mutlu"]))

    if "Mutlu" in set(df["duygu"]):
        mutlu = (df["duygu"] == "Mutlu").mean()
        oneriler.append(("Mutlu müşteri oranını haftalık takip edin",
                         f"Bugün mutlu müşteri oranı {yuzde(mutlu)}. Her değişiklikten sonra bu oranın ve satın alma oranının "
                         f"nasıl değiştiğini ölçün; hedef olarak +5 puan koyun."))
    return bulgular, oneriler, genel, sepet


def saatlik_eslestir(kayitlar, fisler):
    """Kişi eşleştirmesi yapmadan, kamera kayıtlarını ve kasa fişlerini SAATLİK toplamlar üzerinden birleştirir.
    kayitlar: zaman, duygu sütunları. fisler: saat, fis_sayisi (ve isteğe bağlı ciro) sütunları."""
    k = kayitlar.copy()
    k["saat"] = pd.to_datetime(k["zaman"]).dt.hour
    k["olumsuz"] = k["duygu"].isin(OLUMSUZ)
    k["mutlu"] = k["duygu"] == "Mutlu"
    kamera = k.groupby("saat").agg(ziyaretci=("duygu", "size"), olumsuz=("olumsuz", "mean"), mutlu=("mutlu", "mean"))
    f = fisler.copy()
    f["saat"] = f["saat"].astype(str).str.extract(r"(\d{1,2})")[0].astype(int)
    kolonlar = {"fis_sayisi": "sum"} | ({"ciro": "sum"} if "ciro" in f else {})
    kasa = f.groupby("saat").agg(kolonlar).rename(columns={"fis_sayisi": "fis"})
    tablo = kamera.join(kasa, how="inner")
    tablo["donusum"] = (tablo["fis"] / tablo["ziyaretci"]).clip(upper=1.0)
    return tablo.reset_index()


def rapor_metni(kaynak_adi, df, duygu, yas, bulgular, oneriler, genel, sepet):
    satirlar = [f"# Mağaza analiz raporu", "", f"Veri kaynağı: {kaynak_adi}",
                f"Rapor tarihi: {datetime.now().strftime('%d.%m.%Y %H:%M')}", "",
                "## Özet", f"- Ziyaretçi: {len(df)}", f"- Satın alma oranı: {yuzde(genel)}"]
    if sepet:
        satirlar.append(f"- Ortalama sepet: {sayi_tr(sepet)} TL")
    satirlar += ["", "## Duyguya göre satın alma", "| Duygu | Ziyaret | Satın alma oranı |", "|---|---|---|"]
    satirlar += [f"| {i} | {int(r.ziyaret)} | {yuzde(r.oran)} |" for i, r in duygu.iterrows()]
    satirlar += ["", "## Yaş grubuna göre satın alma", "| Yaş grubu | Ziyaret | Satın alma oranı |", "|---|---|---|"]
    satirlar += [f"| {i} | {int(r.ziyaret)} | {yuzde(r.oran)} |" for i, r in yas.iterrows()]
    satirlar += ["", "## Bulgular"] + [f"- **{b}:** {a}" for b, a, _ in bulgular]
    satirlar += ["", "## Mağaza ne yapmalı?"] + [f"{i}. **{b}.** {a}" for i, (b, a) in enumerate(oneriler, 1)]
    return "\n".join(satirlar)


# =====================================================================
# ANLIK ÇEKİM RAPORU: her çekim ayrı bir kayıt; zaman şeridi, duygu profili, güven
# =====================================================================
def yazi_rengi(hex_renk):
    """Açık renkli zeminde koyu, koyu zeminde beyaz yazı."""
    r, g, b = hex_rgb(hex_renk)
    return "#2b1d00" if (0.299 * r + 0.587 * g + 0.114 * b) > 170 else "#ffffff"


def anlik_cekim_raporu():
    df = pd.DataFrame([k for k in ss.kayitlar if k.get("kaynak") == "Anlık" and k.get("cekim")])
    if df.empty:
        bos_durum("Henüz anlık çekim yok", "Anlık çekim sayfasında fotoğraf çektikçe her çekim burada ayrı ayrı görünür.")
        st.write("")
        _, orta, _ = st.columns([2, 1, 2])
        orta.button("Anlık çekime git", key="r_anlik", on_click=git, args=("Anlık çekim",), type="primary")
        return

    # Her çekimin özeti: en emin olunan yüz o çekimin sonucu sayılır
    ana = df.loc[df.groupby("cekim")["guven"].idxmax()].sort_values("cekim")
    yuz_sayisi = df.groupby("cekim").size()
    en = df["duygu"].value_counts()
    kpi_satiri([
        ("Çekim", f"{len(ana)}", f"{ana['zaman'].min()[11:16]} ile {ana['zaman'].max()[11:16]} arası", BORDO),
        ("İncelenen yüz", f"{len(df)}", f"Çekim başına {len(df) / len(ana):.1f}".replace(".", ","), GUL),
        ("Ortalama güven", yuzde(df["guven"].mean()), f"{int((df['guven'] < 0.5).sum())} yüzde model emin değil", ALTIN),
        ("En sık duygu", en.index[0], f"{en.iloc[0]} yüz, {yuzde(en.iloc[0] / len(df))}", DUYGU_RENK[en.index[0]])])
    st.write("")

    with st.container(border=True):
        kart_basligi("Çekimler zaman sırasıyla", "her kutu bir çekim; rengi o çekimdeki duygu")
        kutular = ""
        for _, r in ana.iterrows():
            renk = DUYGU_RENK[r["duygu"]]
            ek = f", +{yuz_sayisi[r['cekim']] - 1} yüz" if yuz_sayisi[r["cekim"]] > 1 else ""
            kutular += (f'<div style="background:{renk};color:{yazi_rengi(renk)}"><small>Çekim {int(r["cekim"])}, '
                        f'{r["zaman"][11:16]}</small><b>{r["duygu"]} {yuzde(r["guven"])}</b>'
                        f'<span>{r["yas_grubu"]} yaş{ek}</span></div>')
        st.markdown(f'<div class="serit">{kutular}</div>', unsafe_allow_html=True)

    sol, sag = st.columns(2, gap="medium")
    with sol:
        with st.container(border=True):
            kart_basligi("Ortalama duygu profili", "7 duygunun ortalama olasılığı")
            st.markdown(duygu_cubuklari(np.mean(np.stack(df["olasiliklar"].to_list()), axis=0)), unsafe_allow_html=True)
            st.caption("Yalnızca en yüksek duyguyu değil, modelin bütün duygulara verdiği olasılıkları ortalar. "
                       "Örneğin \"Nötr\" çıkan bir yüzde mutluluk payı da burada görünür.")
    with sag:
        with st.container(border=True):
            kart_basligi("Modelin emin olma düzeyi", "çekim başına")
            gd = ana.assign(no=ana["cekim"].astype(int).astype(str))
            cubuk = alt.Chart(gd).mark_bar(size=22, cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
                x=alt.X("no:N", sort=list(gd["no"]), title="Çekim", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("guven:Q", title="Güven", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                color=alt.Color("duygu:N", legend=None,
                                scale=alt.Scale(domain=DUYGULAR, range=[DUYGU_RENK[d] for d in DUYGULAR])),
                tooltip=[alt.Tooltip("no:N", title="Çekim"), alt.Tooltip("duygu:N", title="Duygu"),
                         alt.Tooltip("guven:Q", title="Güven", format=".0%")])
            esik = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(color=KIRMIZI, strokeDash=[5, 4]).encode(y="y:Q")
            ciz(cubuk + esik, 230)
            st.caption("Kırmızı çizginin altındaki çekimlerde model emin değil; ışığı düzeltip yeniden çekmek iyi olur.")

    with st.expander(f"Bütün çekimler ({len(df)} yüz)"):
        tablo = df[["cekim", "zaman", "duygu", "yas_grubu", "guven"]].rename(
            columns={"cekim": "Çekim", "zaman": "Zaman", "duygu": "Duygu", "yas_grubu": "Yaş grubu", "guven": "Güven"})
        st.dataframe(tablo, hide_index=True)
    st.download_button("Anlık çekim raporunu indir (CSV)", tablo.to_csv(index=False).encode("utf-8-sig"),
                       "anlik_cekim_raporu.csv", "text/csv")



# =====================================================================
# CANLI KAMERA RAPORU: izleme oturumları, zamana göre duygu akışı, gergin anlar
# =====================================================================
def canli_kamera_raporu():
    df = pd.DataFrame([k for k in ss.kayitlar if k.get("kaynak") == "Canlı"])
    if df.empty:
        bos_durum("Henüz canlı kamera kaydı yok", "Canlı kamera sayfasında \"Rapora kaydet\" açıkken Başlat'a bas; "
                                                 "seçtiğin aralıkla kaydedilen sonuçlar burada toplanır.")
        st.write("")
        _, orta, _ = st.columns([2, 1, 2])
        orta.button("Canlı kameraya git", key="r_canli", on_click=git, args=("Canlı kamera",), type="primary")
        return

    df["zaman_dt"] = pd.to_datetime(df["zaman"])
    df["oturum"] = df["oturum"].fillna(1).astype(int)
    df["olumsuz"] = df["duygu"].isin(OLUMSUZ)
    oturumlar = df.groupby("oturum").agg(baslangic=("zaman_dt", "min"), bitis=("zaman_dt", "max"),
                                          kayit=("duygu", "size"), olumsuz=("olumsuz", "mean"),
                                          duygu=("duygu", lambda x: x.mode()[0]))
    sure = (oturumlar["bitis"] - oturumlar["baslangic"]).dt.total_seconds().sum()
    en = df["duygu"].value_counts()
    kpi_satiri([
        ("Canlı kayıt", f"{len(df)}", f"{len(oturumlar)} izleme oturumunda", BORDO),
        ("İzleme süresi", f"{int(sure // 60)} dk {int(sure % 60)} sn", "Kayıt alınan süre", ALTIN),
        ("En sık duygu", en.index[0], f"Kayıtların {yuzde(en.iloc[0] / len(df))}'i", DUYGU_RENK[en.index[0]]),
        ("Olumsuz duygu oranı", yuzde(df["olumsuz"].mean()), "Kızgın, iğrenme, korku, üzgün", KIRMIZI)])
    st.write("")

    # Zaman dilimi: kısa izlemede 10 saniyelik, uzun izlemede 1 dakikalık dilimler
    toplam_aralik = (df["zaman_dt"].max() - df["zaman_dt"].min()).total_seconds()
    dilim, dilim_ad = ("10s", "10 saniyelik") if toplam_aralik <= 600 else ("1min", "1 dakikalık")
    df["dilim"] = df["zaman_dt"].dt.floor(dilim)

    with st.container(border=True):
        kart_basligi("Zamana göre duygu akışı", f"{dilim_ad} dilimlerde duyguların payı")
        akis = df.groupby(["dilim", "duygu"]).size().reset_index(name="adet")
        ciz(alt.Chart(akis).mark_area(interpolate="monotone").encode(
            x=alt.X("dilim:T", title="Saat", axis=alt.Axis(format="%H:%M:%S")),
            y=alt.Y("adet:Q", stack="normalize", title="Pay", axis=alt.Axis(format="%")),
            color=alt.Color("duygu:N", scale=alt.Scale(domain=DUYGULAR, range=[DUYGU_RENK[d] for d in DUYGULAR]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[alt.Tooltip("dilim:T", format="%H:%M:%S", title="Saat"), alt.Tooltip("duygu:N", title="Duygu"),
                     alt.Tooltip("adet:Q", title="Kayıt")]), 260)

    sol, sag = st.columns(2, gap="medium")
    with sol:
        with st.container(border=True):
            kart_basligi("Gergin anlar", "olumsuz duyguların en yüksek olduğu dilimler")
            gergin = (df.groupby("dilim").agg(olumsuz=("olumsuz", "mean"), kayit=("duygu", "size"))
                      .query("kayit >= 2 and olumsuz >= 0.5").sort_values("olumsuz", ascending=False).head(3))
            if gergin.empty:
                st.markdown(f'<div class="bulgu" style="--renk:{DUYGU_RENK["Mutlu"]}"><b>Gergin an yok</b>'
                            '<span>Hiçbir dilimde olumsuz duygular yarıyı geçmedi.</span></div>', unsafe_allow_html=True)
            for t, r in gergin.iterrows():
                st.markdown(f'<div class="bulgu" style="--renk:{KIRMIZI}"><b>{t:%H:%M:%S} civarı: '
                            f'olumsuz duygu {yuzde(r["olumsuz"])}</b><span>{int(r["kayit"])} kayıt. Bu anda kasa ya da '
                            'reyon yoğunluğuna bakmak, personel desteği göndermek iyi olabilir.</span></div>',
                            unsafe_allow_html=True)
    with sag:
        with st.container(border=True):
            kart_basligi("Duygu dağılımı")
            pay = df["duygu"].value_counts(normalize=True).reindex(DUYGULAR, fill_value=0)
            st.markdown(duygu_cubuklari(pay.to_numpy()), unsafe_allow_html=True)

    with st.container(border=True):
        kart_basligi("İzleme oturumları", "her Başlat ile Durdur arası bir oturum")
        satirlar = ""
        for no, r in oturumlar.iterrows():
            sn = int((r["bitis"] - r["baslangic"]).total_seconds())
            satirlar += (f'<tr><td>{no}</td><td>{r["baslangic"]:%H:%M:%S}</td><td>{r["bitis"]:%H:%M:%S}</td>'
                         f'<td>{sn // 60} dk {sn % 60} sn</td><td>{int(r["kayit"])}</td>'
                         f'<td><span class="etiket-hap" style="background:{DUYGU_RENK[r["duygu"]]}">{r["duygu"]}</span></td>'
                         f'<td>{yuzde(r["olumsuz"])}</td></tr>')
        st.markdown('<table class="tablo"><tr><th>Oturum</th><th>Başlangıç</th><th>Bitiş</th><th>Süre</th>'
                    f'<th>Kayıt</th><th>En sık duygu</th><th>Olumsuz</th></tr>{satirlar}</table>', unsafe_allow_html=True)

    tablo = df[["oturum", "zaman", "duygu", "yas_grubu", "guven"]].rename(
        columns={"oturum": "Oturum", "zaman": "Zaman", "duygu": "Duygu", "yas_grubu": "Yaş grubu", "guven": "Güven"})
    st.write("")
    st.download_button("Canlı kamera raporunu indir (CSV)", tablo.to_csv(index=False).encode("utf-8-sig"),
                       "canli_kamera_raporu.csv", "text/csv")



# =====================================================================
# GİRİŞ: mağaza yöneticisi kullanıcı adı ve şifreyle girer
# =====================================================================
# Şifre dosyada açık yazılmaz; PBKDF2 (SHA-256, 200 bin tur) ile tuzlanmış özeti saklanır.
# yonetici.json .gitignore'da olduğu için GitHub'a yüklenmez.
YONETICI_DOSYA = "yonetici.json"
SIFRE_TUR = 200_000
DENEME_SINIRI, KILIT_SANIYE = 5, 30


def sifre_ozeti(sifre, tuz):
    return hashlib.pbkdf2_hmac("sha256", sifre.encode("utf-8"), bytes.fromhex(tuz), SIFRE_TUR).hex()


def yonetici_oku():
    if not os.path.exists(YONETICI_DOSYA):
        return None
    with open(YONETICI_DOSYA, encoding="utf-8") as f:
        return json.load(f)


def yonetici_kaydet(kullanici, sifre):
    tuz = secrets.token_hex(16)
    with open(YONETICI_DOSYA, "w", encoding="utf-8") as f:
        json.dump({"kullanici": kullanici, "tuz": tuz, "ozet": sifre_ozeti(sifre, tuz)}, f, ensure_ascii=False)


def cikis_yap():
    """Oturumdaki her şeyi (kayıtlar, bellekteki fotoğraflar) siler ve giriş ekranına döner."""
    for anahtar in list(ss.keys()):
        del ss[anahtar]


def giris_ekrani():
    st.markdown('<style>section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], '
                '[data-testid="stExpandSidebarButton"] { display: none; } .block-container { max-width: 1080px; padding-top: 3rem; }</style>',
                unsafe_allow_html=True)
    sol, sag = st.columns([1.15, 1], gap="large")
    with sol:
        st.markdown(f'<div class="giris-sol"><div><div class="marka-kutu" style="border:none;padding:0">{logo_svg(64, yuz="#fbf3ec", goz=BORDO)}'
                    '<div><div class="marka">Duygu Analizi</div><div class="marka-alt" style="color:#f1dcd6">'
                    'Mağaza müşteri analizi</div></div></div>'
                    '<h1>MÜŞTERİNİN YÜZÜ,<br><i>MAĞAZANIN PUSULASI</i></h1>'
                    '<p>Kameradaki yüzlerden duygu ve yaş grubunu tahmin eder, satışla birleştirip mağazaya ne '
                    'yapması gerektiğini söyler.</p></div>'
                    '<ul><li>7 duygu ve 6 yaş grubu, kendi eğittiğimiz modellerle</li>'
                    '<li>Fotoğraf saklanmaz, kimse tanınmaz</li>'
                    '<li>Yalnızca mağaza yöneticisi erişebilir</li></ul></div>', unsafe_allow_html=True)
    with sag:
        hesap = yonetici_oku()
        if hesap is None:  # ilk açılış: yönetici hesabını kendisi oluşturur
            st.markdown('<div class="giris-baslik">YÖNETİCİ HESABI OLUŞTUR</div>'
                        '<div class="giris-ac">Uygulama ilk kez açılıyor. Mağaza yöneticisinin kullanıcı adını ve '
                        'şifresini belirle; sonraki girişlerde bunlar istenecek.</div>', unsafe_allow_html=True)
            with st.form("hesap_olustur"):
                kullanici = st.text_input("Kullanıcı adı", placeholder="magaza.yoneticisi")
                sifre = st.text_input("Şifre", type="password", help="En az 8 karakter.")
                sifre2 = st.text_input("Şifre (tekrar)", type="password")
                if st.form_submit_button("Hesabı oluştur ve gir"):
                    if len(kullanici.strip()) < 3:
                        st.error("Kullanıcı adı en az 3 karakter olmalı.")
                    elif len(sifre) < 8:
                        st.error("Şifre en az 8 karakter olmalı.")
                    elif sifre != sifre2:
                        st.error("Şifreler aynı değil. İkisini de yeniden yaz.")
                    else:
                        yonetici_kaydet(kullanici.strip(), sifre)
                        ss.giris_yapildi, ss.kullanici = True, kullanici.strip()
                        st.rerun()
            return

        st.markdown('<div class="giris-baslik">YÖNETİCİ GİRİŞİ</div>'
                    '<div class="giris-ac">Devam etmek için mağaza yöneticisi hesabınla gir.</div>', unsafe_allow_html=True)
        kalan = ss.get("kilit_bitis", 0) - time.time()
        with st.form("giris"):
            kullanici = st.text_input("Kullanıcı adı")
            sifre = st.text_input("Şifre", type="password")
            gonder = st.form_submit_button("Giriş yap")
        if gonder:
            if kalan > 0:
                st.error(f"Çok fazla hatalı deneme. {kalan:.0f} saniye sonra yeniden dene.")
            elif (hmac.compare_digest(kullanici.strip(), hesap["kullanici"])
                  and hmac.compare_digest(sifre_ozeti(sifre, hesap["tuz"]), hesap["ozet"])):
                ss.giris_yapildi, ss.kullanici, ss.hatali_deneme = True, hesap["kullanici"], 0
                st.rerun()
            else:
                ss.hatali_deneme = ss.get("hatali_deneme", 0) + 1
                if ss.hatali_deneme >= DENEME_SINIRI:
                    ss.kilit_bitis, ss.hatali_deneme = time.time() + KILIT_SANIYE, 0
                    st.error(f"{DENEME_SINIRI} kez hatalı giriş yapıldı. {KILIT_SANIYE} saniye bekle.")
                else:
                    st.error(f"Kullanıcı adı ya da şifre hatalı. Kalan deneme: {DENEME_SINIRI - ss.hatali_deneme}.")


if not ss.get("giris_yapildi"):
    giris_ekrani()
    # Kullanıcı adı ve şifre yazılırken modeller hazırlansın; girişten sonra analiz beklemeden çalışır
    if not MODEL_DURUMU["hazir"]:
        try:
            modelleri_hazirla(ss.surum)
        except Exception:
            pass  # hata varsa analiz sırasında ayrıntısıyla gösterilir
    st.stop()


# =====================================================================
# KENAR ÇUBUĞU
# =====================================================================
with st.sidebar:
    st.markdown(f'<div class="marka-kutu">{logo_svg(48)}<div><div class="marka">Duygu Analizi</div>'
                '<div class="marka-alt">Mağaza müşteri analizi</div></div></div>', unsafe_allow_html=True)
    st.radio("Menü", SAYFALAR, key="mod", label_visibility="collapsed",
             format_func=lambda sayfa: f":material/{SAYFA_IKON[sayfa]}: {sayfa}")
    st.write("")
    with st.expander("Yüz tespit ayarları"):
        st.radio("Yöntem", TESPIT_SECENEKLERI, key="tespit")
        if yunet is None:
            st.caption("YuNet modeli indirilemedi; klasik yöntem kullanılıyor.")
        st.slider("YuNet güven eşiği", 0.5, 0.95, step=0.05, key="esik",
                  disabled=ss.tespit != TESPIT_YUNET, help="Yükseltirsen yalnızca çok net yüzler algılanır.")
        st.toggle("Yüz noktalarını göster", key="noktalar", disabled=ss.tespit != TESPIT_YUNET)
        st.toggle("Yüzü hizala (göz hizası)", key="hizala", disabled=ss.tespit != TESPIT_YUNET)
    toplam = len(ss.kayitlar)
    son = ss.kayitlar[-1] if ss.kayitlar else None
    son_yazi = f"Son kayıt: {son['duygu']}, {son['yas_grubu']} yaş" if son else "Henüz analiz yapılmadı"
    hazir = MODEL_DURUMU["hazir"]
    st.markdown(f'<div class="model-durum {"hazir" if hazir else ""}">'
                + ("Modeller hazır" if hazir else "Modeller hazırlanıyor") + '</div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="kayit-sayac"><b>{toplam}</b>kayıt. {son_yazi}</div>'
                '<div class="gizlilik">Fotoğraflar kaydedilmez. Raporda yalnızca duygu, yaş grubu ve '
                'zaman bilgisi tutulur.</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="kullanici"><span class="ms">person</span><div><b>{ss.get("kullanici", "")}</b>'
                '<span>Mağaza yöneticisi</span></div></div>', unsafe_allow_html=True)
    st.button("Çıkış yap", on_click=cikis_yap, icon=":material/logout:", key="cikis")

mod = ss.mod
if mod != "Canlı kamera":
    ss.canli = False  # başka sayfaya geçince kamera kapansın

# =====================================================================
# SAYFA: ANA SAYFA
# =====================================================================
if mod == "Ana sayfa":
    # Kahraman alanı: sistemin ne yaptığını tek bakışta anlatır
    haplar = ""
    for i, d_ad in enumerate(DUYGULAR):
        aci = math.radians(i * 360 / len(DUYGULAR) - 90)
        haplar += (f'<span class="duygu-hap" style="background:{DUYGU_RENK[d_ad]};left:calc(50% + {math.cos(aci) * 40:.0f}% - 2.2rem);'
                   f'top:calc(50% + {math.sin(aci) * 38:.0f}% - 0.8rem)">{d_ad}</span>')
    st.markdown(f'<div class="kahraman"><div class="sol"><div class="ust">Görüntü işleme ile mağaza analizi</div>'
                '<h1>MÜŞTERİNİN YÜZÜ,<br><i>MAĞAZANIN PUSULASI</i></h1>'
                '<p>Kamera müşterinin yüzünü bulur; duygusunu ve yaş grubunu tahmin eder. Satış bilgisiyle '
                'birleşince mağaza hangi saatte, hangi müşteriyi kaybettiğini görür.</p></div>'
                f'<div class="sag">{logo_svg(150)}{haplar}</div></div>', unsafe_allow_html=True)
    st.write("")
    b1, b2, b3, _ = st.columns([1, 1, 1, 1.6])
    b1.button("Canlı kamera", key="g3", on_click=git, args=("Canlı kamera",), type="primary", icon=":material/videocam:")
    b2.button("Anlık çekim", key="g2", on_click=git, args=("Anlık çekim",), icon=":material/photo_camera:")
    b3.button("Fotoğraf yükle", key="g1", on_click=git, args=("Fotoğraf yükle",), icon=":material/image:")
    st.markdown(f'<div class="ozellikler">'
                f'<div><span class="ms">mood</span><div><b>Duygu</b><span>7 duygu, test doğruluğu {MODEL_BASARI["duygu"]}</span></div></div>'
                f'<div><span class="ms">groups</span><div><b>Yaş grubu</b><span>6 grup, test doğruluğu {MODEL_BASARI["yas"]}</span></div></div>'
                '<div><span class="ms">shield_lock</span><div><b>Gizlilik</b><span>Fotoğraf saklanmaz, kimse tanınmaz</span></div></div>'
                '</div>', unsafe_allow_html=True)
    sim = ornek_magaza_gunu(tuple(YAS_GRUPLARI))
    sim_df, sim_duygu, sim_yas, _ = magaza_tablolari(sim)

    # Üstteki dört kart: oturumda inceleme yapıldıysa gerçek kayıtlardan, yapılmadıysa örnek günden (simülasyon)
    if ss.kayitlar:
        kd = pd.DataFrame(ss.kayitlar)
        d_say, y_say = kd["duygu"].value_counts(), kd["yas_grubu"].value_counts()
        kpi_satiri([
            ("İncelenen yüz", f"{len(kd)} kişi", f"{kd['zaman'].min()[11:16]} ile {kd['zaman'].max()[11:16]} arası", BORDO),
            ("Baskın duygu", f"{d_say.index[0]} ({yuzde(d_say.iloc[0] / len(kd))})", f"{d_say.iloc[0]} kişi", ALTIN),
            ("En sık yaş grubu", f"{y_say.index[0]} yaş", f"Müşterilerin {yuzde(y_say.iloc[0] / len(kd))}'i", GUL),
            ("Olumlu duygu oranı", yuzde(kd["duygu"].isin(["Mutlu", "Şaşkın"]).mean()), "Mutlu ve şaşkın müşteriler", KIRMIZI)])
        st.caption("Kartlar bu oturumda yapılan incelemelerden hesaplanıyor.")
    else:
        d_say = sim_df["duygu"].value_counts()
        kalabalik = sim_yas["ziyaret"].idxmax()
        kpi_satiri([
            ("Ziyaretçi", f"{len(sim_df)} kişi", "Örnek mağaza günü", BORDO),
            ("Baskın duygu", f"{d_say.index[0]} ({yuzde(d_say.iloc[0] / len(sim_df))})", f"{d_say.iloc[0]} kişi", ALTIN),
            ("En kalabalık yaş grubu", f"{kalabalik} yaş", f"Müşterilerin {yuzde(sim_yas['ziyaret'].max() / len(sim_df))}'i", GUL),
            ("Satın alma oranı", yuzde(sim_df["satin_aldi"].mean()), "Örnek mağaza günü", KIRMIZI)])
        st.caption("Henüz inceleme yapılmadı. Kartlar varsayımlarla üretilmiş örnek mağaza gününü (simülasyon) gösteriyor; "
                   "ilk incelemeden sonra gerçek kayıtlarla dolar.")
    st.write("")

    sol, sag = st.columns([1.1, 1], gap="medium")
    with sol:
        with st.container(border=True):
            kart_basligi("Son kayıtlar", f"toplam {len(ss.kayitlar)}" if ss.kayitlar else "")
            if ss.kayitlar:
                kayit_tablosu(ss.kayitlar, 6)
                st.button("Raporları aç", key="g5", on_click=git, args=("Raporlar",))
            else:
                bos_durum("Kayıt yok", "Kamerayla ya da fotoğrafla yaptığın incelemeler burada listelenir.")
    with sag:
        with st.container(border=True):
            kart_basligi("Duyguya göre satın alma oranı", "örnek gün, simülasyon")
            g = sim_duygu.sort_values("oran", ascending=False)
            st.markdown(cubuklar_html(g["oran"].to_numpy(), list(g.index), [DUYGU_RENK[d] for d in g.index]),
                        unsafe_allow_html=True)
            st.caption(f"{len(sim)} ziyaretlik simülasyon: oranlar varsayımdır, gerçek satış verisi değildir.")
            st.button("Mağaza raporunu aç", key="g0", on_click=git, args=("Mağaza raporu",))

    with st.container(border=True):
        kart_basligi("Sistem mağazada nasıl çalışır")
        st.markdown('<div class="adimlar">'
                    '<div><b>Kamera müşteriyi görür</b><span>Giriş ya da kasa önündeki kamera görüntüsü</span></div>'
                    '<div><b>Yüz bulunur ve hizalanır</b><span>YuNet yüzü ve 5 yüz noktasını işaretler</span></div>'
                    '<div><b>Duygu ve yaş tahmin edilir</b><span>Kendi eğittiğimiz iki derin öğrenme modeli</span></div>'
                    '<div><b>Satış verisiyle birleşir</b><span>Kasa kaydı: satın aldı mı, ne kadar harcadı</span></div>'
                    '<div><b>Mağazaya öneri üretilir</b><span>Personel, kampanya ve vitrin kararları için rapor</span></div>'
                    '</div>', unsafe_allow_html=True)

# =====================================================================
# SAYFA: FOTOĞRAF YÜKLE
# =====================================================================
elif mod == "Fotoğraf yükle":
    sayfa_basligi("Fotoğraf yükle", "Bilgisayarından bir fotoğraf seç. Fotoğraftaki bütün yüzler bulunup incelenir.")

    if ss.yukleme is None:
        dosya = st.file_uploader("Fotoğraf seçin (JPG veya PNG)", type=["jpg", "jpeg", "png"],
                                 key=f"yukle_{ss.yukle_key}")
        st.caption("Yüzlerin net ve önden göründüğü fotoğraflar en iyi sonucu verir.")
        if dosya:
            rgb = np.array(Image.open(dosya).convert("RGB"))
            if rgb.shape[1] > 1400:
                oran = 1400 / rgb.shape[1]
                rgb = cv2.resize(rgb, None, fx=oran, fy=oran, interpolation=cv2.INTER_AREA)
            ss.lab_yukleme = (rgb, datetime.now().strftime("%H:%M"))  # yalnızca bellekte, diske yazılmaz
            ss.lab_secim = "yukleme"
            gunluk = []
            with st.status("Fotoğraf inceleniyor", expanded=True) as durum:
                ss.yukleme = analiz_et(rgb, True, "Fotoğraf", gunluk=gunluk, yaz=durum.write)
                durum.update(label="İnceleme tamamlandı", state="complete")
            ss.yukleme_gunluk = gunluk
            st.rerun()
    else:
        c1, c2, c3, _ = st.columns([1.2, 1, 1.4, 1.6])
        c1.button("Başka fotoğraf yükle", on_click=yeni_yukleme, type="primary")
        c2.button("Raporları gör", on_click=git, args=("Raporlar",))
        c3.button("Ön işleme adımlarını gör", key="lab_git_y", on_click=laba_git, args=("yukleme",))
        st.write("")
        sonuc_ekrani(*ss.yukleme, gunluk=ss.yukleme_gunluk)

# =====================================================================
# SAYFA: ANLIK ÇEKİM
# =====================================================================
elif mod == "Anlık çekim":
    sayfa_basligi("Anlık çekim", "Kameraya bak ve fotoğraf çek. Sonuç ayrıntılı olarak gösterilir.")

    if ss.cekim is None:
        _, orta, _ = st.columns([1, 3, 1])
        with orta:
            foto = st.camera_input("Fotoğraf çek", key=f"cam_{ss.cam_key}", label_visibility="collapsed")
            st.toggle("Ayna görüntüsü", key="ayna",
                      help="Fotoğrafı canlı kameradaki gibi sağ-sol çevrilmiş gösterir. Sonucu etkilemez: "
                           "model yüzü hem normal hem aynalanmış hâliyle değerlendirir.")
        if foto:
            rgb = np.array(Image.open(foto).convert("RGB"))
            if ss.ayna:
                rgb = np.ascontiguousarray(cv2.flip(rgb, 1))
            ss.lab_cekim = (rgb, datetime.now().strftime("%H:%M"))  # laboratuvara otomatik gider; diske yazılmaz
            ss.lab_secim = "cekim"
            gunluk = []
            with st.status("Fotoğraf inceleniyor", expanded=True) as durum:
                ss.cekim = analiz_et(rgb, True, "Anlık", gunluk=gunluk, yaz=durum.write)
                durum.update(label="İnceleme tamamlandı", state="complete")
            ss.cekim_gunluk = gunluk
            st.rerun()
    else:
        c1, c2, c3, _ = st.columns([1.2, 1, 1.4, 1.6])
        c1.button("Yeni fotoğraf çek", on_click=yeni_cekim, type="primary")
        c2.button("Raporları gör", on_click=git, args=("Raporlar",))
        c3.button("Ön işleme adımlarını gör", key="lab_git_c", on_click=laba_git, args=("cekim",))
        st.write("")
        sonuc_ekrani(*ss.cekim, gunluk=ss.cekim_gunluk)

# =====================================================================
# SAYFA: CANLI KAMERA
# =====================================================================
elif mod == "Canlı kamera":
    sayfa_basligi("Canlı kamera", "Görüntü akarken yüzler sürekli incelenir. İstersen sonuçlar belirli aralıklarla "
                                  "rapora da eklenir.")

    c1, c2, c3, c4 = st.columns([1, 1, 1.3, 2.2], vertical_alignment="center")
    c1.button("Başlat", on_click=canli_ayarla, args=(True,), disabled=ss.canli, type="primary")
    c2.button("Durdur", on_click=canli_ayarla, args=(False,), disabled=not ss.canli)
    c3.toggle("Rapora kaydet", key="canli_kaydet", disabled=ss.canli,
              help="Kapalıyken yalnızca izlenir, hiçbir kayıt tutulmaz.")
    c4.select_slider("Kayıt aralığı (saniye)", options=[2, 5, 10, 30], key="canli_aralik",
                     disabled=ss.canli or not ss.canli_kaydet,
                     help="Kamera kişileri ayırt etmez; aynı kişi her aralıkta yeniden kaydedilir.")

    sol, sag = st.columns([3, 2], gap="large")
    video, panel = sol.empty(), sag.empty()

    if not ss.canli:
        with video.container():
            bos_durum("Kamera kapalı", "İncelemeyi başlatmak için Başlat'a bas.")
        panel.markdown('<div class="ozet"><b>Canlı sonuçlar</b><span>Kamera açılınca duygu ve yaş tahminleri '
                       'burada görünür.</span></div>', unsafe_allow_html=True)
    else:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # küçük çözünürlük = daha hızlı işlem
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        son_kayit = son_panel = 0.0
        son_sonuclar = []
        kare_sayisi, t0 = 0, time.time()
        try:
            while ss.canli:
                ret, frame = cap.read()
                if not ret:
                    ss.canli = False
                    st.error("Kamera açılamadı. Kamerayı kullanan başka bir uygulama (Zoom, Teams vb.) varsa kapat.")
                    break
                rgb = cv2.flip(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), 1)  # ayna görüntüsü
                simdi = time.time()
                kaydet = ss.canli_kaydet and simdi - son_kayit >= ss.canli_aralik
                if kare_sayisi % CANLI_ANALIZ_ARALIGI == 0:
                    goruntu, sonuclar = analiz_et(rgb, kaydet, "Canlı", tta=False)
                    son_sonuclar = sonuclar
                    if kaydet and sonuclar:
                        son_kayit = simdi
                else:  # arada modeli çalıştırmadan son sonucu yeni kareye çiz
                    sonuclar = son_sonuclar
                    goruntu = sonuclari_ciz(rgb, sonuclar)
                video.image(goruntu, channels="RGB", width="stretch", output_format="JPEG")

                kare_sayisi += 1
                if simdi - son_panel > 0.5:
                    fps = kare_sayisi / max(simdi - t0, 1e-6)
                    if sonuclar:
                        s = sonuclar[0]
                        icerik = karar_html(s["duygu"], s["guven"], s["yas_grubu"]) + duygu_cubuklari(s["olasiliklar"])
                        if len(sonuclar) > 1:
                            icerik += f'<p class="kayit-sayac">Görüntüde {len(sonuclar) - 1} kişi daha var.</p>'
                    else:
                        icerik = '<p class="kayit-sayac">Yüz aranıyor...</p>'
                    panel.markdown(f'{icerik}<p class="kayit-sayac" style="margin-top:1rem">'
                                   f'Saniyede {fps:.1f} kare. '
                                   + (f'Rapora {ss.canli_aralik} saniyede bir kaydediliyor, toplam kayıt: {len(ss.kayitlar)}.'
                                      if ss.canli_kaydet else 'Rapora kaydedilmiyor.') + '</p>',
                                   unsafe_allow_html=True)
                    son_panel = simdi
        finally:
            cap.release()

# =====================================================================
# SAYFA: ÖN İŞLEME LABORATUVARI
# =====================================================================
elif mod == "Ön işleme laboratuvarı":
    sayfa_basligi("Ön işleme laboratuvarı",
                  "Bir yüzün modele girene kadar geçtiği görüntü işleme adımlarını sırayla incele.")

    duygu_model, yas_model = modeller()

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

    def adim(no, baslik):
        st.markdown(f'<div class="adim-baslik"><span class="no">{no}</span><span class="ad">{baslik}</span></div>',
                    unsafe_allow_html=True)

    # Laboratuvarda ayrıca fotoğraf çekilmez: Anlık çekimde ya da Fotoğraf yükle'de kullanılan son görüntü
    # buraya kendiliğinden gelir. Görüntüler yalnızca oturum boyunca bellekte durur, diske yazılmaz.
    secenekler = {}
    if ss.lab_cekim is not None:
        secenekler["cekim"] = f"Son anlık çekim ({ss.lab_cekim[1]})"
    if ss.lab_yukleme is not None:
        secenekler["yukleme"] = f"Son yüklenen fotoğraf ({ss.lab_yukleme[1]})"
    secenekler["dosya"] = "Başka bir fotoğraf seç"
    if ss.lab_secim not in secenekler:
        ss.lab_secim = next(iter(secenekler))
    st.radio("Görüntü", list(secenekler), key="lab_secim", horizontal=True, format_func=secenekler.get,
             label_visibility="collapsed")

    rgb = None
    if ss.lab_secim == "cekim":
        rgb = ss.lab_cekim[0]
    elif ss.lab_secim == "yukleme":
        rgb = ss.lab_yukleme[0]
    else:
        dosya = st.file_uploader("Fotoğraf seçin", type=["jpg", "jpeg", "png"], key="lab_dosya")
        if dosya:
            rgb = np.array(Image.open(dosya).convert("RGB"))

    if rgb is None:
        if ss.lab_cekim is None:
            bos_durum("Henüz anlık çekim yok", "Anlık çekim sayfasında fotoğraf çektiğinde o fotoğraf buraya "
                                               "kendiliğinden gelir ve adımları burada görürsün.")
            st.write("")
            _, orta, _ = st.columns([2, 1, 2])
            orta.button("Anlık çekime git", key="lab_cek", on_click=git, args=("Anlık çekim",), type="primary")
        else:
            bos_durum("Bir fotoğraf seç", "Seçtiğin fotoğrafın işlem adımları burada görünecek.")
    else:
        if rgb.shape[1] > 1400:
            rgb = cv2.resize(rgb, None, fx=1400 / rgb.shape[1], fy=1400 / rgb.shape[1], interpolation=cv2.INTER_AREA)
        yuzler = yuz_bul(rgb)
        if not yuzler:
            # Yüz yoksa da görüntünün geçtiği genel adımları göster
            gri_tum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            st.markdown("### İşlem hattı")
            s1, s2, s3 = st.columns(3)
            s1.image(rgb, caption="1. Orijinal", width="stretch")
            s2.image(gri_tum, caption="2. Gri ton", width="stretch")
            s3.image(cv2.equalizeHist(gri_tum), caption="3. Histogram eşitleme", width="stretch")
            bos_durum("Yüz bulunamadı", "Bu yüzden yüze özel adımlar (tespit, hizalama, kırpma, model girdisi) "
                                        "gösterilemiyor. Yüzün kameraya dönük ve aydınlık olduğu bir görüntü dene "
                                        "ya da sol menüden tespit eşiğini düşür.")
        else:
            secim = 0
            if len(yuzler) > 1:
                secim = st.selectbox("İncelenecek yüz", range(len(yuzler)), format_func=lambda i: f"Yüz {i + 1}")
            yuz = yuzler[secim]
            k = yuz_kesitleri(rgb, yuz)
            H, W = rgb.shape[:2]
            kal = max(2, round(min(H, W) / 220))

            # İşlem hattı: bütün aşamalar tek satırda, hemen fotoğrafın altında
            def yuz_bolgesi(img):
                x, y, w, h = k["kare"]
                p = w // 2
                return img[max(0, y - p):min(H, y + h + p), max(0, x - p):min(W, x + w + p)]

            tespitli = rgb.copy()
            x0_, y0_, w0_, h0_ = k["kare"]
            odak_koseleri(tespitli, x0_, y0_, w0_, h0_, KALEM, kal + 1)
            if yuz["noktalar"] is not None:
                noktalari_ciz(tespitli, yuz["noktalar"], kal)
            st.markdown("### İşlem hattı")
            st.caption("Çektiğin fotoğraf, modele girene kadar soldan sağa bu aşamalardan geçiyor. "
                       "Her aşamanın ayrıntısı aşağıda.")
            hat = [(rgb, "1. Orijinal"), (yuz_bolgesi(tespitli), "2. Yüz tespiti"),
                   (yuz_bolgesi(k["hizali"]), "3. Hizalama"), (buyut(k["rgb_yuz"]), "4. Kare kırpma"),
                   (buyut(k["gri_yuz"]), "5. Gri ton"), (buyut(cv2.equalizeHist(k["gri_yuz"])), "6. Histogram eşitleme"),
                   (girdi_goruntusu(duygu_model, k), f"7. Model girdisi ({duygu_model.bilgi.get('boyut')} px)")]
            for kol, (resim, etiket) in zip(st.columns(len(hat)), hat):
                kol.image(resim, caption=etiket, width="stretch")

            # 1. Tespit
            adim(1, f"Yüz tespiti: {ss.tespit}")
            isaretli = rgb.copy()
            for j, yz in enumerate(yuzler):
                x, y, w, h = kare_kutu(yz["kutu"], W, H)
                odak_koseleri(isaretli, x, y, w, h, KALEM if j == secim else (125, 134, 139), kal + 1)
                if yz["noktalar"] is not None:
                    noktalari_ciz(isaretli, yz["noktalar"], kal)
            a, b = st.columns([3, 2], gap="large")
            a.image(isaretli, width="stretch")
            with b:
                st.markdown(kpi("Bulunan yüz", len(yuzler), ss.tespit), unsafe_allow_html=True)
                if yuz["skor"] is not None:
                    st.markdown(kpi("Tespit güveni", f"{yuz['skor'] * 100:.0f}%", "YuNet'in bu yüz için verdiği skor"),
                                unsafe_allow_html=True)
                    st.markdown(kpi("Yüz noktası", "5", "İki göz, burun ve iki ağız kenarı", KIRMIZI),
                                unsafe_allow_html=True)
                else:
                    st.caption("Haar Cascade yalnızca kutu verir. Güven skoru ve yüz noktaları için YuNet'i seç.")

            # 2. Hizalama
            adim(2, "Hizalama")
            if yuz["noktalar"] is None:
                st.caption("Hizalama göz noktalarına ihtiyaç duyar; YuNet seçiliyken çalışır.")
            else:
                x, y, w, h = k["kare"]
                p = w // 2
                y0, y1, x0, x1 = max(0, y - p), min(H, y + h + p), max(0, x - p), min(W, x + w + p)
                a, b, c = st.columns(3, gap="large")
                a.image(rgb[y0:y1, x0:x1], caption="Önce", width="stretch")
                b.image(k["hizali"][y0:y1, x0:x1], width="stretch",
                        caption=f"Sonra: {abs(k['aci']):.1f}° döndürüldü" if abs(k["aci"]) >= 3
                        else "Sonra: eğim 3°'den az, döndürmeye gerek yok")
                c.markdown(f'<div class="ozet"><b>Neden hizalanır?</b><span>Başı eğik yüzlerde gözler aynı '
                           f'hizada değildir. Görüntü, iki göz yatay olacak şekilde döndürülür; böylece model '
                           f'her yüzü aynı duruşta görür. Ölçülen eğim {k["aci"]:.1f}°.</span></div>',
                           unsafe_allow_html=True)

            # 3. Kırpma, gri ton, histogram eşitleme, model girdisi
            adim(3, "Kırpma, gri ton, histogram eşitleme ve model girdisi")
            esit = cv2.equalizeHist(k["gri_yuz"])
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.image(buyut(k["rgb_yuz"]), caption="Kare kırpma", width="stretch")
            c2.image(buyut(k["gri_yuz"]), caption="Gri ton", width="stretch")
            c3.image(buyut(esit), caption="Histogram eşitleme", width="stretch")
            c4.image(girdi_goruntusu(duygu_model, k), width="stretch",
                     caption=f"Duygu modelinin gördüğü ({duygu_model.bilgi.get('boyut')} piksel)")
            c5.image(girdi_goruntusu(yas_model, k), width="stretch",
                     caption=f"Yaş modelinin gördüğü ({yas_model.bilgi.get('boyut')} piksel, {yas_model.bilgi.get('renk')})")

            with st.container(border=True):
                st.markdown("**Histogram: eşitlemeden önce ve sonra**")
                st.caption("Eşitleme, piksel parlaklıklarını 0 ile 255 arasına yayar; karanlık ya da soluk "
                           "fotoğraflarda yüz ayrıntıları belirginleşir.")
                hist = pd.DataFrame({
                    "parlaklik": np.tile(np.arange(256), 2),
                    "piksel": np.concatenate([np.bincount(k["gri_yuz"].ravel(), minlength=256),
                                              np.bincount(esit.ravel(), minlength=256)]),
                    "durum": ["Önce"] * 256 + ["Sonra"] * 256})
                ciz(alt.Chart(hist).mark_area(opacity=0.6, interpolate="step").encode(
                    x=alt.X("parlaklik:Q", title="Parlaklık (0 siyah, 255 beyaz)", scale=alt.Scale(domain=[0, 255])),
                    y=alt.Y("piksel:Q", title="Piksel sayısı", stack=None),
                    color=alt.Color("durum:N", title=None,
                                    scale=alt.Scale(domain=["Önce", "Sonra"], range=[ALTIN, LACIVERT]))), 220)

            # 4. Klasik filtreler
            adim(4, "Klasik görüntü işleme filtreleri")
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
            st.caption("Bu filtreler modele verilmez. CNN'in ilk katmanlarının kendi kendine öğrendiği kenar ve "
                       "doku özelliklerini gözle görülür hale getirmek için eklendi.")

            # 5. Sonuç
            adim(5, "Modelin kararı")
            d_ol = duygu_model.tahmin(k["gri_yuz"], k["rgb_yuz"])
            y_ol = yas_model.tahmin(k["gri_yuz"], k["rgb_pay"])
            di, yi = int(np.argmax(d_ol)), int(np.argmax(y_ol))
            a, b = st.columns(2, gap="large")
            with a, st.container(border=True):
                st.markdown(karar_html(DUYGULAR[di], float(d_ol[di]), YAS_GRUPLARI[yi]) + duygu_cubuklari(d_ol),
                            unsafe_allow_html=True)
            with b, st.container(border=True):
                st.markdown(f'<div class="karar"><span class="duygu">{YAS_GRUPLARI[yi]} yaş</span>'
                            f'<span class="oran">{y_ol[yi] * 100:.0f}%</span></div>{yas_cubuklari(y_ol)}',
                            unsafe_allow_html=True)

# =====================================================================
# SAYFA: RAPORLAR
# =====================================================================
elif mod == "Raporlar":
    sayfa_basligi("Raporlar", "Bu oturumda yapılan bütün incelemelerin özeti: duygu, yaş grubu ve zamana göre dağılım.")

    sekme_genel, sekme_anlik, sekme_canli = st.tabs(["Genel rapor", "Anlık çekim raporu", "Canlı kamera raporu"])
    with sekme_genel:
        if not ss.kayitlar:
            bos_durum("Henüz kayıt yok", "Rapor için önce bir fotoğraf yükle ya da kamerayla inceleme yap.")
            st.write("")
            _, orta, _ = st.columns([2, 1, 2])
            orta.button("Kamerayla çek", key="r_genel", on_click=git, args=("Anlık çekim",), type="primary")
        else:
            df_tum = pd.DataFrame(ss.kayitlar).drop(columns=["cekim", "oturum", "olasiliklar"], errors="ignore")
            kaynaklar = sorted(df_tum["kaynak"].unique())
            secili = st.multiselect("Kaynak", kaynaklar, default=kaynaklar)
            df = df_tum[df_tum["kaynak"].isin(secili)]

            if df.empty:
                st.info("Seçili kaynaklara uyan kayıt yok.")
            else:
                en_duygu = df["duygu"].mode()[0]
                en_yas = df["yas_grubu"].mode()[0]
                mutlu_oran = (df["duygu"] == "Mutlu").mean() * 100
                olumsuz_oran = df["duygu"].isin(["Kızgın", "İğrenme", "Korku", "Üzgün"]).mean() * 100

                k1, k2, k3, k4 = st.columns(4, gap="large")
                k1.markdown(kpi("İncelenen yüz", len(df), f"{df['zaman'].min()[11:16]} ile {df['zaman'].max()[11:16]} arası"),
                            unsafe_allow_html=True)
                k2.markdown(kpi("En sık duygu", en_duygu, "", DUYGU_RENK[en_duygu]), unsafe_allow_html=True)
                k3.markdown(kpi("En sık yaş grubu", en_yas), unsafe_allow_html=True)
                k4.markdown(kpi("Mutlu oranı", f"{mutlu_oran:.0f}%", f"Olumsuz duygular: {olumsuz_oran:.0f}%",
                                DUYGU_RENK["Mutlu"]), unsafe_allow_html=True)
                st.write("")

                renk_olcek = alt.Scale(domain=DUYGULAR, range=[DUYGU_RENK[d] for d in DUYGULAR])
                d_df = pd.DataFrame({"duygu": DUYGULAR, "adet": [int((df["duygu"] == d).sum()) for d in DUYGULAR]})
                y_df = pd.DataFrame({"yas_grubu": YAS_GRUPLARI,
                                     "adet": [int((df["yas_grubu"] == y).sum()) for y in YAS_GRUPLARI]})

                g1, g2 = st.columns(2, gap="large")
                with g1:
                    st.markdown("### Duygu dağılımı")
                    ciz(alt.Chart(d_df).mark_bar(size=18).encode(
                        y=alt.Y("duygu:N", sort="-x", title=None),
                        x=alt.X("adet:Q", title="Kişi sayısı", axis=alt.Axis(tickMinStep=1)),
                        color=alt.Color("duygu:N", scale=renk_olcek, legend=None),
                        tooltip=[alt.Tooltip("duygu:N", title="Duygu"), alt.Tooltip("adet:Q", title="Kişi")]))
                with g2:
                    st.markdown("### Yaş grubu dağılımı")
                    ciz(alt.Chart(y_df).mark_bar(size=34).encode(
                        x=alt.X("yas_grubu:N", sort=YAS_GRUPLARI, title="Yaş grubu", axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("adet:Q", title="Kişi sayısı", axis=alt.Axis(tickMinStep=1)),
                        color=alt.Color("yas_grubu:N", legend=None,
                                        scale=alt.Scale(domain=YAS_GRUPLARI, range=YAS_RENK[:len(YAS_GRUPLARI)])),
                        tooltip=[alt.Tooltip("yas_grubu:N", title="Yaş"), alt.Tooltip("adet:Q", title="Kişi")]))

                g3, g4 = st.columns(2, gap="large")
                with g3:
                    st.markdown("### Yaş grubuna göre duygular")
                    ct = df.groupby(["yas_grubu", "duygu"]).size().reset_index(name="adet")
                    esik = ct["adet"].max() / 2
                    taban = alt.Chart(ct).encode(
                        x=alt.X("duygu:N", sort=DUYGULAR, title=None, axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("yas_grubu:N", sort=YAS_GRUPLARI, title=None))
                    isi = taban.mark_rect().encode(
                        color=alt.Color("adet:Q", legend=None, scale=alt.Scale(range=["#f3e9e4", LACIVERT])),
                        tooltip=["yas_grubu", "duygu", "adet"])
                    yazi = taban.mark_text(fontSize=13, fontWeight="bold").encode(
                        text="adet:Q", color=alt.condition(f"datum.adet > {esik}", alt.value("white"), alt.value(MUREKKEP)))
                    ciz(isi + yazi)
                with g4:
                    st.markdown("### Zamana göre kişi sayısı")
                    zt = df.assign(dakika=pd.to_datetime(df["zaman"]).dt.floor("min"))
                    zt = zt.groupby(["dakika", "duygu"]).size().reset_index(name="adet")
                    ciz(alt.Chart(zt).mark_bar().encode(
                        x=alt.X("dakika:T", title="Saat", axis=alt.Axis(format="%H:%M")),
                        y=alt.Y("adet:Q", stack=True, title="Kişi sayısı", axis=alt.Axis(tickMinStep=1)),
                        color=alt.Color("duygu:N", scale=renk_olcek, legend=None),
                        tooltip=[alt.Tooltip("dakika:T", format="%H:%M", title="Saat"), "duygu", "adet"]))

                with st.expander(f"Bütün kayıtlar ({len(df)})"):
                    st.dataframe(df.rename(columns={"zaman": "Zaman", "kaynak": "Kaynak", "duygu": "Duygu",
                                                    "yas_grubu": "Yaş grubu", "guven": "Güven"}), hide_index=True)

                c1, c2, _ = st.columns([1, 1, 3])
                c1.download_button("CSV olarak indir", df.to_csv(index=False).encode("utf-8-sig"),
                                   "duygu_analizi.csv", "text/csv")
                c2.button("Kayıtları temizle", on_click=kayitlari_temizle)
    with sekme_anlik:
        anlik_cekim_raporu()
    with sekme_canli:
        canli_kamera_raporu()

# =====================================================================
# SAYFA: MAĞAZA RAPORU
# =====================================================================
elif mod == "Mağaza raporu":
    sayfa_basligi("Mağaza raporu", "Müşterilerin duygusu satın almayı nasıl etkiliyor ve mağaza hangi yolu izlemeli?")

    KAYNAK_SIM, KAYNAK_OTURUM, KAYNAK_CSV = "Örnek mağaza günü", "Bu oturumun kayıtları", "CSV dosyası yükle"
    KAYNAK_KASA = "Kasa fişleriyle saatlik eşleştirme"
    kaynak = st.radio("Veri kaynağı", [KAYNAK_SIM, KAYNAK_OTURUM, KAYNAK_CSV, KAYNAK_KASA], horizontal=True,
                      key="magaza_kaynak")
    veri = None

    if kaynak == KAYNAK_SIM:
        st.markdown('<div class="simulasyon"><b>Simülasyon.</b> Bu veri, sistemin bir mağazada nasıl kullanılacağını '
                    'göstermek için varsayımlarla üretildi: öğle ve akşam saatleri kalabalık, kalabalıkta gerginlik '
                    'artıyor, satın alma olasılığı duyguya ve yaşa bağlı. Gerçek bir mağazada satın alma bilgisi kasa '
                    'sisteminden gelir.</div>', unsafe_allow_html=True)
        veri = ornek_magaza_gunu(tuple(YAS_GRUPLARI))
    elif kaynak == KAYNAK_OTURUM:
        if not ss.kayitlar:
            bos_durum("Henüz kayıt yok", "Önce kamerayla ya da fotoğrafla birkaç kişiyi incele, sonra burada kimin "
                                         "satın aldığını işaretle.")
        else:
            st.caption("Kamerayla incelenen her kişi için satın alıp almadığını işaretle. Gerçek mağazada bu bilgi "
                       "kasadan otomatik gelir.")
            tablo = pd.DataFrame(ss.kayitlar)[["zaman", "kaynak", "duygu", "yas_grubu"]]
            tablo["satin_aldi"] = False
            veri = st.data_editor(
                tablo, hide_index=True, key="satin_editor", disabled=["zaman", "kaynak", "duygu", "yas_grubu"],
                column_config={"zaman": "Zaman", "kaynak": "Kaynak", "duygu": "Duygu", "yas_grubu": "Yaş grubu",
                               "satin_aldi": st.column_config.CheckboxColumn("Satın aldı")})
            if len(veri) < 20:
                st.caption(f"{len(veri)} kayıt var. Oranlar ancak her grupta en az {MIN_GRUP} kişi olunca "
                           "yorumlanır; demo için birkaç kişiyi daha incelemen iyi olur.")
    else:
        st.caption("Gerekli sütunlar: zaman, duygu, yas_grubu, satin_aldi (1 ya da 0). İsteğe bağlı: tutar (TL).")
        dosya = st.file_uploader("CSV dosyası", type=["csv"], key="magaza_csv")
        if dosya:
            try:
                veri = pd.read_csv(dosya)
                eksik = {"zaman", "duygu", "yas_grubu", "satin_aldi"} - set(veri.columns)
                if eksik:
                    st.error(f"Dosyada şu sütunlar yok: {', '.join(sorted(eksik))}")
                    veri = None
                else:
                    veri["satin_aldi"] = veri["satin_aldi"].astype(str).str.lower().isin(["1", "true", "evet", "e"])
            except Exception as hata:
                st.error(f"CSV okunamadı: {hata}")
                veri = None

    if kaynak == KAYNAK_KASA:
        st.markdown('<div class="simulasyon"><b>Gerçek mağazada otomatik çalışan yöntem.</b> Kamera kimseyi tanımaz ve '
                    'kişileri fişlerle eşleştirmez. Yalnızca saatlik toplamlar karşılaştırılır: o saatte kaç kişi geldi, '
                    'ne kadarı olumsuz görünüyordu, kasada kaç fiş kesildi. Böylece kimse elle işaretleme yapmaz ve '
                    'kişisel veri kişiye bağlanmaz.</div>', unsafe_allow_html=True)
        alt_kaynak = st.radio("Veri", ["Örnek gün (simülasyon)", "Bu oturumun kayıtları ve kasa CSV'si"],
                              horizontal=True, key="kasa_alt_kaynak")
        tablo = None
        if alt_kaynak.startswith("Örnek"):
            sim = ornek_magaza_gunu(tuple(YAS_GRUPLARI))
            sim_saat = pd.to_datetime(sim["zaman"]).dt.hour
            fisler = (sim.assign(saat=sim_saat).groupby("saat")
                      .agg(fis_sayisi=("satin_aldi", "sum"), ciro=("tutar", "sum")).reset_index())
            st.caption("Örnek günün kasa fişleri aşağıdaki gibi; gerçek mağazada bu tablo kasa sisteminden alınır.")
            with st.expander("Kasa fişleri (saatlik)"):
                st.dataframe(fisler.rename(columns={"saat": "Saat", "fis_sayisi": "Fiş sayısı", "ciro": "Ciro (TL)"}),
                             hide_index=True)
            tablo = saatlik_eslestir(sim[["zaman", "duygu"]], fisler)
        else:
            if not ss.kayitlar:
                bos_durum("Henüz kamera kaydı yok", "Önce canlı kamerada 'Rapora kaydet' açıkken ya da fotoğraflarla "
                                                    "birkaç kayıt oluştur.")
            st.caption("Kasa CSV'sinde gerekli sütunlar: saat (ör. 13 ya da 13:00), fis_sayisi. İsteğe bağlı: ciro.")
            fis_dosya = st.file_uploader("Kasa fişleri CSV", type=["csv"], key="kasa_csv")
            if fis_dosya and ss.kayitlar:
                try:
                    fisler = pd.read_csv(fis_dosya)
                    eksik = {"saat", "fis_sayisi"} - set(fisler.columns)
                    if eksik:
                        st.error(f"Kasa dosyasında şu sütunlar yok: {', '.join(sorted(eksik))}")
                    else:
                        tablo = saatlik_eslestir(pd.DataFrame(ss.kayitlar)[["zaman", "duygu"]], fisler)
                except Exception as hata:
                    st.error(f"Kasa dosyası okunamadı: {hata}")

        if tablo is not None and len(tablo) == 0:
            st.warning("Kamera kayıtları ile kasa fişlerinin ortak saati yok. Saat sütununu kontrol et.")
        elif tablo is not None:
            r = tablo["olumsuz"].corr(tablo["donusum"]) if len(tablo) >= 3 else float("nan")
            k1, k2, k3, k4 = st.columns(4, gap="large")
            k1.markdown(kpi("Kameradaki kişi", int(tablo["ziyaretci"].sum()), f"{len(tablo)} saat"), unsafe_allow_html=True)
            k2.markdown(kpi("Kesilen fiş", int(tablo["fis"].sum()), "Kasa sistemine göre", ALTIN), unsafe_allow_html=True)
            k3.markdown(kpi("Dönüşüm", yuzde(tablo["fis"].sum() / tablo["ziyaretci"].sum()), "Fiş sayısı / kişi sayısı",
                            KIRMIZI), unsafe_allow_html=True)
            k4.markdown(kpi("Gerginlik ve satış ilişkisi", "-" if np.isnan(r) else sayi_tr(r, 2),
                            "Korelasyon (-1 ile +1 arası)", DUYGU_RENK["Kızgın"]), unsafe_allow_html=True)

            sol, sag = st.columns([1.3, 1], gap="large")
            with sol:
                st.markdown("### Saatlik gerginlik ve dönüşüm")
                t = tablo.assign(saat_adi=tablo["saat"].map(lambda h: f"{h:02d}:00"))
                nokta = alt.Chart(t).mark_circle(opacity=0.85, color=KIRMIZI).encode(
                    x=alt.X("olumsuz:Q", title="Olumsuz ifadeli müşteri oranı", axis=alt.Axis(format="%")),
                    y=alt.Y("donusum:Q", title="Dönüşüm (fiş / kişi)", axis=alt.Axis(format="%")),
                    size=alt.Size("ziyaretci:Q", title="Kişi", scale=alt.Scale(range=[80, 900])),
                    tooltip=[alt.Tooltip("saat_adi:N", title="Saat"), alt.Tooltip("ziyaretci:Q", title="Kişi"),
                             alt.Tooltip("fis:Q", title="Fiş"), alt.Tooltip("olumsuz:Q", title="Olumsuz", format=".0%"),
                             alt.Tooltip("donusum:Q", title="Dönüşüm", format=".0%")])
                etiket = alt.Chart(t).mark_text(dy=-14, fontSize=11, color=LACIVERT).encode(
                    x="olumsuz:Q", y="donusum:Q", text="saat_adi:N")
                egilim = alt.Chart(t).transform_regression("olumsuz", "donusum").mark_line(
                    color=LACIVERT, strokeDash=[5, 4]).encode(x="olumsuz:Q", y="donusum:Q")
                ciz(nokta + etiket + egilim, 320)
                st.caption("Her nokta bir saat; nokta büyüklüğü o saatteki kişi sayısı. Kesikli çizgi genel eğilim.")
            with sag:
                st.markdown("### Bulgular")
                if not np.isnan(r):
                    guc = "güçlü" if abs(r) >= 0.5 else "orta düzeyde"
                    if r <= -0.3:
                        yorum = (f"Gerginliğin arttığı saatlerde dönüşüm {guc} biçimde düşüyor (korelasyon {sayi_tr(r, 2)}). "
                                 "Olumsuz ifade oranı satış kaybının erken uyarısı olarak kullanılabilir.")
                    elif r >= 0.3:
                        yorum = (f"Bu veride olumsuz ifade ile dönüşüm {guc} biçimde birlikte artıyor (korelasyon {sayi_tr(r, 2)}). "
                                 "Kalabalık saatler hem gerginliği hem satışı artırıyor olabilir.")
                    else:
                        yorum = f"Saatlik gerginlik ile dönüşüm arasında belirgin bir ilişki yok (korelasyon {sayi_tr(r, 2)})."
                    st.markdown(f'<div class="bulgu" style="--renk:{DUYGU_RENK["Kızgın"]}"><b>İlişki</b>'
                                f'<span>{yorum}</span></div>', unsafe_allow_html=True)
                en_kotu = tablo.loc[tablo["donusum"].idxmin()]
                en_gergin = tablo.loc[tablo["olumsuz"].idxmax()]
                st.markdown(f'<div class="bulgu" style="--renk:{ALTIN}"><b>En düşük dönüşüm {int(en_kotu.saat):02d}:00</b>'
                            f'<span>{int(en_kotu.ziyaretci)} kişi geldi, {int(en_kotu.fis)} fiş kesildi '
                            f'(dönüşüm {yuzde(en_kotu.donusum)}). Olumsuz ifade oranı {yuzde(en_kotu.olumsuz)}.</span></div>',
                            unsafe_allow_html=True)
                st.markdown(f'<div class="bulgu" style="--renk:{KIRMIZI}"><b>En gergin saat {int(en_gergin.saat):02d}:00</b>'
                            f'<span>Olumsuz ifade oranı {yuzde(en_gergin.olumsuz)}, dönüşüm {yuzde(en_gergin.donusum)}. '
                            f'Bu saatte ek personel ve hızlı kasa açılması önerilir.</span></div>', unsafe_allow_html=True)
                st.caption("Korelasyon neden-sonuç göstermez; yalnızca iki ölçünün birlikte değiştiğini gösterir.")

            st.download_button("Saatlik tabloyu indir (.csv)",
                               tablo.to_csv(index=False).encode("utf-8-sig"), "saatlik_kasa_eslestirme.csv", "text/csv")

    if veri is not None and len(veri) > 0:
        df, t_duygu, t_yas, t_saat = magaza_tablolari(veri)
        bulgular, oneriler, genel, sepet = bulgular_ve_oneriler(df, t_duygu, t_yas, t_saat)

        k = st.columns(5 if sepet else 4, gap="large")
        k[0].markdown(kpi("Ziyaretçi", len(df), "İncelenen müşteri"), unsafe_allow_html=True)
        k[1].markdown(kpi("Satın alma oranı", yuzde(genel), f"{int(df['satin_aldi'].sum())} müşteri satın aldı", KIRMIZI),
                      unsafe_allow_html=True)
        k[2].markdown(kpi("Mutlu müşteri", yuzde((df["duygu"] == "Mutlu").mean()), "", DUYGU_RENK["Mutlu"]),
                      unsafe_allow_html=True)
        k[3].markdown(kpi("Olumsuz ifade", yuzde(df["olumsuz"].mean()), "Kızgın, üzgün, korku, iğrenme",
                          DUYGU_RENK["Kızgın"]), unsafe_allow_html=True)
        if sepet:
            k[4].markdown(kpi("Ortalama sepet", f"{sayi_tr(sepet)} TL", "Satın alanlarda", ALTIN), unsafe_allow_html=True)

        sol, sag = st.columns([1.25, 1], gap="large")
        with sol:
            st.markdown("### Duyguya göre satın alma oranı")
            g = t_duygu.reset_index()
            cubuk = alt.Chart(g).mark_bar(size=22).encode(
                y=alt.Y("duygu:N", sort="-x", title=None),
                x=alt.X("oran:Q", title="Satın alan müşteri oranı", axis=alt.Axis(format="%")),
                color=alt.Color("duygu:N", legend=None,
                                scale=alt.Scale(domain=DUYGULAR, range=[DUYGU_RENK[d] for d in DUYGULAR])),
                tooltip=[alt.Tooltip("duygu:N", title="Duygu"), alt.Tooltip("ziyaret:Q", title="Ziyaret"),
                         alt.Tooltip("oran:Q", title="Satın alma", format=".0%")])
            ortalama = alt.Chart(pd.DataFrame({"genel": [genel]})).mark_rule(
                color=LACIVERT, strokeDash=[4, 3], size=2).encode(x="genel:Q")
            ciz(cubuk + ortalama, 290)
            st.caption(f"Kesikli çizgi: genel satın alma oranı ({yuzde(genel)}).")
        with sag:
            st.markdown("### Bulgular")
            if bulgular:
                for baslik, aciklama, renk in bulgular[:3]:
                    st.markdown(f'<div class="bulgu" style="--renk:{renk}"><b>{baslik}</b><span>{aciklama}</span></div>',
                                unsafe_allow_html=True)
            else:
                st.caption(f"Bulgu çıkarmak için her grupta en az {MIN_GRUP} kişi gerekiyor.")

        if len(t_saat) >= 2:
            st.markdown("### Gün içinde kalabalık, gerginlik ve satış")
            s_df = t_saat.reset_index()
            s_df["saat_adi"] = s_df["saat"].map(lambda h: f"{h:02d}:00")
            ziyaret = alt.Chart(s_df).mark_bar(color="#c9d3e6", size=26).encode(
                x=alt.X("saat_adi:N", title="Saat", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("ziyaret:Q", title="Ziyaretçi"),
                tooltip=[alt.Tooltip("saat_adi:N", title="Saat"), alt.Tooltip("ziyaret:Q", title="Ziyaretçi")])
            oranlar = s_df.melt(id_vars=["saat_adi"], value_vars=["oran", "olumsuz"], var_name="olcu", value_name="deger")
            oranlar["olcu"] = oranlar["olcu"].map({"oran": "Satın alma oranı", "olumsuz": "Olumsuz ifade oranı"})
            cizgi = alt.Chart(oranlar).mark_line(point=True, strokeWidth=3).encode(
                x=alt.X("saat_adi:N"),
                y=alt.Y("deger:Q", title="Oran", axis=alt.Axis(format="%")),
                color=alt.Color("olcu:N", title=None, scale=alt.Scale(
                    domain=["Satın alma oranı", "Olumsuz ifade oranı"], range=[DUYGU_RENK["Mutlu"], DUYGU_RENK["Kızgın"]])),
                tooltip=[alt.Tooltip("saat_adi:N", title="Saat"), alt.Tooltip("olcu:N", title="Ölçü"),
                         alt.Tooltip("deger:Q", title="Değer", format=".0%")])
            st.altair_chart(grafik(alt.layer(ziyaret, cizgi).resolve_scale(y="independent"), 300)
                            .configure_legend(orient="top"), theme=None)
            st.caption("Gri sütunlar ziyaretçi sayısı (sol eksen), çizgiler oranlar (sağ eksen).")

        st.markdown("### Yaş grubu ve duyguya göre satın alma oranı")
        h = df.groupby(["yas_grubu", "duygu"]).agg(ziyaret=("satin_aldi", "size"), oran=("satin_aldi", "mean")).reset_index()
        h = h[h["ziyaret"] >= 3]
        if len(h):
            yas_sira = [g for g in YAS_GRUPLARI if g in set(h["yas_grubu"])]
            taban = alt.Chart(h).encode(x=alt.X("duygu:N", sort=DUYGULAR, title=None, axis=alt.Axis(labelAngle=0)),
                                        y=alt.Y("yas_grubu:N", sort=yas_sira, title=None))
            isi = taban.mark_rect().encode(
                color=alt.Color("oran:Q", legend=None, scale=alt.Scale(domain=[0, max(0.6, h["oran"].max())],
                                                                       range=["#fff3c4", "#ff9f1c", "#e5383b"])),
                tooltip=[alt.Tooltip("yas_grubu:N", title="Yaş"), alt.Tooltip("duygu:N", title="Duygu"),
                         alt.Tooltip("ziyaret:Q", title="Ziyaret"), alt.Tooltip("oran:Q", title="Satın alma", format=".0%")])
            yazi = taban.mark_text(fontSize=12, fontWeight="bold", color=LACIVERT).encode(text=alt.Text("oran:Q", format=".0%"))
            ciz(isi + yazi, 260)
            st.caption("Boş hücreler: o grupta 3'ten az ziyaretçi var.")

        sol, sag = st.columns([1.25, 1], gap="large")
        with sol:
            st.markdown("### Mağaza ne yapmalı?")
            if oneriler:
                st.markdown("".join(f'<div class="oneri"><span class="no">{i}</span><div><b>{b}</b><span>{a}</span></div></div>'
                                    for i, (b, a) in enumerate(oneriler, 1)), unsafe_allow_html=True)
            else:
                st.caption("Öneri üretmek için daha fazla veri gerekiyor.")
        with sag:
            if len(bulgular) > 3:
                st.markdown("### Diğer bulgular")
                for baslik, aciklama, renk in bulgular[3:]:
                    st.markdown(f'<div class="bulgu" style="--renk:{renk}"><b>{baslik}</b><span>{aciklama}</span></div>',
                                unsafe_allow_html=True)
            st.markdown("### Raporu indir")
            metin = rapor_metni(kaynak + (" (simülasyon)" if kaynak == KAYNAK_SIM else ""), df, t_duygu, t_yas,
                                bulgular, oneriler, genel, sepet)
            st.download_button("Analiz raporu (.md)", metin.encode("utf-8"), "magaza_analiz_raporu.md", "text/markdown")
            st.download_button("Veri (.csv)", df.drop(columns=["olumsuz", "saat"]).to_csv(index=False).encode("utf-8-sig"),
                               "magaza_verisi.csv", "text/csv")

# =====================================================================
# SAYFA: MODEL BİLGİSİ
# =====================================================================
elif mod == "Model bilgisi":
    sayfa_basligi("Model bilgisi", "Modellerin nasıl eğitildiği, ne kadar başarılı oldukları ve sürümler arasındaki fark.")

    def resim_goster(dosya, baslik):
        if os.path.exists(dosya):
            st.markdown(f"**{baslik}**")
            st.image(dosya, width="stretch")
        else:
            st.caption(f"{dosya} bulunamadı. Proje klasörüne koyarsan burada görünür.")

    def model_sekmesi(m, ad, veri_v1):
        b = m.bilgi
        k1, k2, k3 = st.columns(3, gap="large")
        k1.markdown(kpi("Test doğruluğu", f"%{m.basari}", b.get("veri_setleri", veri_v1), KIRMIZI), unsafe_allow_html=True)
        k2.markdown(kpi("Sınıf sayısı", len(m.siniflar), ", ".join(m.siniflar)), unsafe_allow_html=True)
        k3.markdown(kpi("Model", "MobileNetV2" if m.surum != "v1" else "Kendi CNN",
                        f"Sürüm {m.surum}, giriş {b.get('boyut')}×{b.get('boyut')} piksel, {b.get('renk')}"),
                    unsafe_allow_html=True)
        ekler = list((b.get("ayri_dogruluk") or {}).items())
        if b.get("tta_dogrulugu"):
            ekler.append(("Ayna ortalamasıyla", b["tta_dogrulugu"]))
        if b.get("komsu_dahil"):
            ekler.append(("En fazla 1 grup hatayla", b["komsu_dahil"]))
        if ekler:
            st.write("")
            for kol, (etiket, deger) in zip(st.columns(len(ekler), gap="large"), ekler):
                alt_yazi = "Bu veri setinin test kısmında" if etiket in ("FER2013", "AffectNet", "FairFace", "UTKFace") else ""
                kol.markdown(kpi(etiket, f"%{deger}", alt_yazi), unsafe_allow_html=True)
        st.write("")
        if ad == "duygu":
            resim_goster(f"ornek_duygular_{m.surum}.png" if m.surum != "v1" else "ornek_duygular.png",
                         "Eğitim verisinden örnekler")
        a, c = st.columns(2, gap="large")
        with a:
            resim_goster(f"{m.onek}_egitim_grafigi.png", "Eğitim grafiği")
        with c:
            resim_goster(f"{m.onek}_confusion_matrix.png", "Karışıklık matrisi (confusion matrix)")

    t1, t2, t3, t4 = st.tabs(["Duygu modeli", "Yaş modeli", "Sürümlerin karşılaştırması", "Yöntem"])
    with t1:
        model_sekmesi(duygu_ozeti, "duygu", "FER2013")
    with t2:
        model_sekmesi(yas_ozeti, "yas", "UTKFace")
    with t3:
        satirlar = ["Duygu veri seti", "Duygu test doğruluğu", "Yaş veri seti", "Yaş grupları",
                    "Yaş test doğruluğu", "Yaş (komşu grup dahil)", "Model ve eğitim yöntemi"]
        sutunlar = {"": satirlar,
                    "v1": ["FER2013 (35 bin)", f"%{ESKI_BASARI['duygu']}", "UTKFace (23 bin)",
                           ", ".join(ESKI_YAS_GRUPLARI), f"%{ESKI_BASARI['yas']}", "-",
                           "Sıfırdan CNN, 48×48 gri"]}
        yontem = {"v2": "MobileNetV2 transfer learning, 96×96",
                  "v3": "v2 ile aynı model; label smoothing, AdamW, random erasing, daha derin ince ayar"}
        for v in ("v2", "v3"):
            if surum_var(v):
                bl = surum_bilgisi(v)
                sutunlar[v] = [bl["duygu"].get("veri_setleri", "-"), f"%{bl['duygu'].get('test_dogrulugu')}",
                               bl["yas"].get("veri_setleri", "-"), ", ".join(bl["yas"]["siniflar"]),
                               f"%{bl['yas'].get('test_dogrulugu')}",
                               f"%{bl['yas']['komsu_dahil']}" if bl["yas"].get("komsu_dahil") else "-", yontem[v]]
        st.dataframe(pd.DataFrame(sutunlar), hide_index=True)
        st.caption("v1'in yaş grupları farklı olduğu için yaş doğruluğu birebir karşılaştırılamaz. "
                   "v2 ve v3 aynı veri ve aynı test kümesiyle ölçüldü; aradaki fark yalnızca eğitim yönteminden gelir. "
                   f"Uygulama şu an {ss.surum} sürümünü kullanıyor.")
    with t4:
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown("### Görüntü ön işleme")
            st.markdown("1. **Yüz tespiti:** YuNet (derin öğrenme) ya da Haar Cascade (klasik). YuNet 5 yüz noktası da verir.\n"
                        "2. **Hizalama ve kırpma:** Gözler yatay olacak şekilde döndürülür. Duygu için kare yüz, yaş için kenar boşluklu yüz kesilir.\n"
                        "3. **Gri ton ve histogram eşitleme** (duygu modeli): ışık farkları dengelenir.\n"
                        "4. **Yeniden boyutlandırma:** v1'de 48×48, v2 ve v3'te 96×96 piksel.\n"
                        "5. **Normalizasyon:** piksel değerleri modelin beklediği aralığa çekilir.\n"
                        "6. **Veri artırma** (yalnızca eğitimde): çevirme, döndürme, yakınlaştırma, parlaklık; v3'te ayrıca rastgele silme.")
        with b:
            st.markdown("### Model ve eğitim")
            st.markdown("- **Transfer learning:** ImageNet'te 1,2 milyon resimle önceden eğitilmiş MobileNetV2 tabanı.\n"
                        "- Üstünde: global ortalama havuzlama, dropout (0,3), softmax.\n"
                        "- **1. aşama:** taban dondurulur, yalnızca yeni katmanlar eğitilir.\n"
                        "- **2. aşama:** tabanın son katmanları da düşük öğrenme oranıyla eğitilir (ince ayar).\n"
                        "- **Ezberlemeye karşı:** erken durdurma, dropout, veri artırma, sınıf ağırlıkları; "
                        "v3'te ayrıca label smoothing ve weight decay (AdamW).\n"
                        "- **Tahmin anında:** yüz ve aynalanmış hali birlikte değerlendirilip ortalaması alınır.")

# Sayfa ekrana çizildikten sonra modeller (henüz yüklenmediyse) hazırlanır
if mod != "Canlı kamera":
    if not MODEL_DURUMU["hazir"]:
        modelleri_hazirla(ss.surum)
