import os
import base64
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
from pathlib import Path
import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, UnidentifiedImageError
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

BASE_DIR = Path(__file__).resolve().parent
SIZE = (224, 224)
# Urutan alfabetis dari class_names = sorted(train_counts.keys()) di Colab.
# Urutan kelas HARUS sama persis dengan class_names di Colab.
CLASSES = [
    "Healthy",
    "Bacterial Erysipelas",
    "Greasy Pig Disease",
    "Environmental Dermatitis",
    "Environmental Sunburn",
    "Pityriasis Rosea",
    "Ringworm",
    "Parasitic Mange",
    "Foot and Mouth Disease",
    "Swinepox"
]

# Isi dengan akurasi data uji dari notebook, mis. "91.2%". None = tidak ditampilkan.
AKURASI=None

st.set_page_config(page_title="SwineDerm AI", page_icon="🐷", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{--red:#d91e4f;--wine:#4a0f2b;--ink:#17213a;--muted:#5d6579;--line:#f6cfd8;--soft:#fdf0f3;}
.stApp{background:radial-gradient(ellipse at 0% 0%,#ffd3dd 0,transparent 45%),radial-gradient(ellipse at 100% 30%,#e9d8f7 0,transparent 45%),radial-gradient(ellipse at 15% 100%,#ffe3cf 0,transparent 45%),#fcf5f7;background-attachment:fixed;color:var(--ink);}
.stApp p,.stApp label,.stApp button,.stApp h1,.stApp h2,.stApp h3,.stApp div{font-family:'Inter',sans-serif;}
header[data-testid="stHeader"],section[data-testid="stSidebar"],[data-testid="collapsedControl"]{display:none;}
.block-container{max-width:1180px;padding-top:1.2rem;}
.brand{display:flex;gap:12px;align-items:center;}
.brand i{width:46px;height:46px;border-radius:14px;background:var(--wine);color:#fff;display:grid;place-items:center;font:800 26px sans-serif;}
.brand b{font-size:21px;display:block;}.brand small{color:var(--muted);}
.stTabs [data-baseweb="tab-list"]{gap:28px;border-bottom:1px solid #e8e3e7;}
.stTabs [data-baseweb="tab"]{padding:12px 4px;}
.stTabs [aria-selected="true"] p{color:var(--red);font-weight:600;}
.stTabs [data-baseweb="tab-highlight"]{background:var(--red);}
.hero{margin:14px 0 26px;border-radius:22px;padding:46px 48px;display:flex;justify-content:space-between;align-items:center;gap:20px;
background:linear-gradient(#ffffff0a 1px,transparent 1px) 0 0/34px 34px,linear-gradient(90deg,#ffffff0a 1px,transparent 1px) 0 0/34px 34px,linear-gradient(115deg,#3d0a24,#6a1638 60%,#8c2a4a);}
.hero *{color:#fff;}.hero h1{font-size:48px;font-weight:800;margin:14px 0 8px;padding:0;}
.hero p{max-width:540px;color:#f3dbe3;font-size:17px;}
.pill{display:inline-block;border:1px solid #ffffff55;background:#ffffff18;border-radius:30px;padding:6px 16px;font-size:13px;font-weight:600;}
.hero img{width:270px;}
@media(max-width:800px){.hero img{display:none}.hero{padding:30px 24px}}
.grid{display:grid;gap:18px;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));margin:8px 0 26px;}
.card{background:#fff;border:1px solid var(--line);border-radius:14px;padding:18px 20px;box-shadow:0 6px 16px -10px #d91e4f55;display:flex;gap:14px;align-items:center;}
.card i{flex:none;width:48px;height:48px;border-radius:12px;background:linear-gradient(135deg,#f47a92,#e8486c);color:#fff;display:grid;place-items:center;font-style:normal;font-weight:700;font-size:17px;}
.card b{display:block;font-size:17px;}.card span{color:var(--muted);font-size:13px;}
.title h3{margin:0;padding:0;}.title p{color:var(--muted);}
[data-testid="stFileUploader"] section{background:var(--soft);border:2px dashed #ee7c98;border-radius:16px;padding:40px 20px;flex-direction:column;gap:14px;}
[data-testid="stFileUploaderDropzoneInstructions"]{display:none;}
[data-testid="stFileUploader"] section::before{content:"Seret dan lepas foto kulit babi di sini, atau klik tombol di bawah";font-weight:700;font-size:19px;text-align:center;}
[data-testid="stFileUploader"] section::after{content:"JPG, PNG, atau WEBP, maksimal 10 MB";color:var(--muted);font-size:13px;}
[data-testid="stFileUploader"] section button,.stButton button{background:var(--red);color:#fff;border:0;border-radius:10px;padding:.65rem 1.6rem;font-weight:600;}
[data-testid="stFileUploader"] section button:hover,.stButton button:hover{background:#b0143c;color:#fff;}
.stButton button{width:100%;}
[data-testid="stImage"] img{border-radius:16px;}
.result{display:flex;gap:22px;align-items:center;background:#fff;border:1px solid var(--line);border-radius:18px;padding:24px;margin-bottom:18px;}
.result h2{margin:2px 0 8px;padding:0;font-size:28px;color:var(--wine);}.score{color:var(--muted);font-size:14px;}
.ring{flex:none;width:120px;height:120px;border-radius:50%;display:grid;place-items:center;}
.ring span{width:94px;height:94px;border-radius:50%;background:#fff;display:grid;place-items:center;font-weight:800;font-size:20px;}
.row{margin-bottom:12px;}.row div{display:flex;justify-content:space-between;font-size:14px;margin-bottom:5px;}.row em{font-style:normal;}
.row span{display:block;height:8px;border-radius:8px;background:#f1e1e6;overflow:hidden;}.row b{display:block;height:100%;background:#c59aa7;}.row.top b{background:var(--red);}
.foot{background:#f0eff3;border:1px solid #e2e0e7;border-radius:12px;padding:14px;text-align:center;color:var(--muted);font-size:13px;margin-top:28px;}
.badge{display:inline-block;background:#fff3cd;color:#7a4d00;border:1px solid #f0b429;border-radius:30px;padding:7px 16px;font-weight:700;font-size:14px;margin-bottom:16px;}
</style>""", unsafe_allow_html=True)

SVG="""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 260 260" fill="none" stroke="#ff9db4" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">
<circle cx="130" cy="130" r="112" stroke-dasharray="130 24"/><circle cx="130" cy="130" r="94" stroke-width="1.5" stroke-dasharray="3 9"/>
<path d="M130 4v30M130 226v30M4 130h30M226 130h30"/>
<path d="M88 104 78 70l36 14q16-6 32 0l36-14-10 34q14 22 8 48-12 34-50 34t-50-34q-6-26 8-48Z"/>
<ellipse cx="130" cy="156" rx="28" ry="20"/><path d="M121 151v10M139 151v10M105 122h2M153 122h2"/></svg>"""
PIG="data:image/svg+xml;base64,"+base64.b64encode(SVG.encode()).decode()

def cards(items):
    st.markdown('<div class="grid">'+"".join(f'<div class="card"><i>{i}</i><div><b>{t}</b><span>{d}</span></div></div>' for i,t,d in items)+'</div>',unsafe_allow_html=True)

def title(t,d):
    st.markdown(f'<div class="title"><h3>{t}</h3><p>{d}</p></div>',unsafe_allow_html=True)

@st.cache_resource
def load_model(name):
    filename = "cnn_model.keras" if name == "CNN" else "mobilenetv2_model.keras"
    path = BASE_DIR / "models" / filename
    if not path.exists():
        raise FileNotFoundError(f"Model belum ditemukan: {path}")
    return tf.keras.models.load_model(str(path), compile=False, safe_mode=False,
        custom_objects={"preprocess_input": preprocess_input})

def prepare(image):
    return np.asarray(image.convert("RGB").resize(SIZE),dtype=np.float32)[None,...]

def smooth_heat(heat):
    # Interpolasi bilinear ke ukuran input, lalu penghalusan Gaussian ringan.
    sigma = min(1.5 * SIZE[0] / heat.shape[0], 12.0)
    big = np.asarray(Image.fromarray(heat.astype(np.float32)).resize(SIZE, Image.BILINEAR))
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    out = np.pad(big, r, mode="edge")
    for axis in (0, 1):
        out = np.apply_along_axis(np.convolve, axis, out, k, mode="valid")
    return out / (out.max() + 1e-8)

def explain(model, image, name, target):
    x = tf.convert_to_tensor(prepare(image))
    if name == "MobileNetV2":
        # Backbone dan classifier dipisah agar Grad-CAM tidak memakai
        # tensor internal yang terputus dari input model luar.
        base = next((l for l in model.layers if isinstance(l, tf.keras.Model)), None)
        if base is None:
            raise ValueError("Backbone MobileNetV2 tidak ditemukan.")
        conv = base.get_layer("out_relu")
        feature = tf.keras.Model(base.inputs, conv.output)
        head = model.layers[model.layers.index(base)+1:]
        x = preprocess_input(x)
    else:
        conv = next(l for l in reversed(model.layers) if isinstance(l, tf.keras.layers.Conv2D))
        feature = tf.keras.Model(model.inputs, conv.output)
        head = model.layers[model.layers.index(conv)+1:]
    with tf.GradientTape() as tape:
        fmap = feature(x, training=False)
        tape.watch(fmap)
        out = fmap
        for layer in head:
            out = layer(out, training=False)
        score = out[:, target]
    grad = tape.gradient(score, fmap)
    if grad is None:
        raise ValueError("Gradien tidak tersedia untuk arsitektur model ini.")
    heat = tf.nn.relu(tf.reduce_sum(fmap[0]*tf.reduce_mean(grad,axis=(0,1,2)),axis=-1))
    heat = (heat/(tf.reduce_max(heat)+1e-8)).numpy()
    # Hanya CNN yang dihaluskan; hasil MobileNetV2 tetap seperti semula.
    return smooth_heat(heat) if name == "CNN" else heat

def plot_heat(image, heat):
    fig, ax = plt.subplots(1,3,figsize=(12,4))
    arr=np.asarray(image.convert("RGB").resize(SIZE))
    ax[0].imshow(arr); ax[0].set_title("Gambar asli")
    ax[1].imshow(heat,cmap="jet",vmin=0,vmax=1); ax[1].set_title("Heatmap")
    ax[2].imshow(arr); ax[2].imshow(heat,cmap="jet",alpha=.4,extent=(0,224,224,0),vmin=0,vmax=1); ax[2].set_title("Overlay")
    for a in ax: a.axis("off")
    fig.tight_layout()
    return fig

INFO={
"Bacterial Erysipelas":"Infeksi bakteri Erysipelothrix. Bercak merah berbentuk belah ketupat, sering disertai demam.",
"Environmental Dermatitis":"Radang kulit akibat iritasi lingkungan, misalnya lantai kasar, lembap, atau bahan kimia.",
"Environmental Sunburn":"Kulit kemerahan, perih, atau mengelupas di bagian yang terpapar matahari.",
"Foot and Mouth Disease":"Penyakit virus yang sangat menular dengan lepuh di moncong, mulut, dan kaki. Wajib dilaporkan.",
"Greasy Pig Disease":"Infeksi Staphylococcus hyicus. Kulit berminyak dan berkerak cokelat, umum pada anak babi.",
"Healthy":"Tidak tampak lesi atau kelainan kulit.",
"Parasitic Mange":"Infestasi tungau. Gatal hebat, kulit menebal dan berkerak.",
"Pityriasis Rosea":"Lesi melingkar kemerahan di perut atau paha babi muda, umumnya sembuh sendiri.",
"Ringworm":"Infeksi jamur berupa bercak melingkar yang bersisik.",
"Swinepox":"Infeksi virus berupa bintil bulat yang kemudian menjadi keropeng.",
}
brand,pick,grad=st.columns([2.4,1.2,1])
brand.markdown('<div class="brand"><i>+</i><div><b>SwineDerm AI</b><small>Pig Skin AI · Skrining kulit babi</small></div></div>',unsafe_allow_html=True)
selected=pick.selectbox("Model",["CNN","MobileNetV2"],index=1,label_visibility="collapsed")
show_heat=grad.toggle("Visualisasi Grad-CAM",True)
scan,catalog,guide,docs=st.tabs(["Analisis Gambar","Katalog 10 Kondisi","Panduan Foto","Dokumentasi"])

with catalog:
    title("Katalog 10 kondisi","Ringkasan kelas yang dikenali model. Diagnosis tetap ditentukan dokter hewan.")
    cards([(n,k,v) for n,(k,v) in enumerate(INFO.items(),1)])
with guide:
    title("Panduan foto","Foto yang jelas membantu model membaca kondisi kulit.")
    cards([("✓","Fokus tajam","Tahan kamera dengan stabil sampai bercak terlihat jelas."),
           ("✓","Jarak dekat","Penuhi bingkai dengan area kulit, kurangi latar belakang."),
           ("✓","Pencahayaan alami","Hindari bayangan keras, pantulan, dan filter warna."),
           ("✓","Kulit bersih","Singkirkan lumpur atau jerami yang menutupi lesi bila aman.")])
with docs:
    title("Dokumentasi","Cara kerja sistem dan batasannya.")
    st.markdown("""**Alur.** Gambar diubah ke RGB 224 × 224 piksel, lalu diklasifikasikan oleh CNN atau MobileNetV2 ke dalam 10 kelas.

**Grad-CAM.** Warna hangat menunjukkan area yang relatif lebih memengaruhi prediksi. Ini bukan peta letak penyakit.

**Batasan.** Kondisi di luar 10 kelas tetap akan dipaksa masuk ke salah satu kelas. Confidence tinggi tidak menjamin hasil benar.""")

with scan:
    extra=f'<span class="pill">Akurasi data uji {AKURASI}</span>' if AKURASI else ""
    st.markdown(f'<div class="hero"><div><span class="pill">Diagnostik veteriner berbasis AI</span><h1>Pig Skin AI</h1><p>Unggah foto kulit babi, lalu lihat perkiraan kondisinya beserta area gambar yang memengaruhi keputusan model.</p>{extra}</div><img src="{PIG}" alt=""></div>',unsafe_allow_html=True)
    cards([("10","10 Kelas","Kondisi kulit babi yang dikenali"),("2","2 Model","CNN dan MobileNetV2"),("px","224 × 224 px","Dimensi gambar input"),("◉","Grad-CAM","Penjelasan visual prediksi")])
    title("Analisis gambar baru","Unggah foto kulit babi untuk memulai klasifikasi.")
    upload=st.file_uploader("Unggah gambar",type=["jpg","jpeg","png","webp"],label_visibility="collapsed")
    img=None
    if upload and upload.size>10*1024*1024:
        st.error("Ukuran file melebihi 10 MB. Kompres gambar lalu unggah lagi.")
    elif upload:
        try:
            img=Image.open(upload).convert("RGB")
        except (UnidentifiedImageError,OSError):
            st.error("File tidak dapat dibaca. Coba gambar lain.")
    if img is not None:
        left,right=st.columns(2,gap="large")
        with left:
            st.image(img,width=560)
            run=st.button("Analisis gambar",type="primary")
        probs=None
        with right:
            if run:
                try:
                    with st.spinner("Menganalisis gambar..."):
                        probs=np.asarray(load_model(selected)(prepare(img),training=False))[0]
                    if len(probs)!=len(CLASSES):
                        raise ValueError("Jumlah output model tidak sama dengan jumlah kelas.")
                    order=np.argsort(probs)[::-1]
                    idx=int(order[0]); pct=probs[idx]*100
                    # hijau >75%, amber <50%, di antaranya pink
                    color="#16a34a" if pct>75 else "#f59e0b" if pct<50 else "#d91e4f"
                    st.markdown(f'<div class="result"><div class="ring" style="background:conic-gradient({color} {pct:.1f}%,#f1e1e6 0)"><span>{pct:.1f}%</span></div><div><div class="score">Prediksi {selected}</div><h2>{CLASSES[idx]}</h2><div class="score">{INFO[CLASSES[idx]]}</div></div></div>',unsafe_allow_html=True)
                    def bars(ids):
                        st.markdown("".join(f'<div class="row{" top" if i==idx else ""}"><div>{CLASSES[i]}<em>{probs[i]*100:.2f}%</em></div><span><b style="width:{probs[i]*100:.2f}%{";background:"+color if i==idx else ""}"></b></span></div>' for i in ids),unsafe_allow_html=True)
                    if pct<50:
                        st.markdown('<span class="badge">⚠️ Keyakinan Rendah — Perlu Verifikasi</span>',unsafe_allow_html=True)
                        bars(order[:1])
                        st.markdown("**Probabilitas kelas lain**")
                        bars(order[1:])
                    else:
                        bars(order[:3])
                        with st.expander("Lihat 7 kelas lainnya"):
                            bars(order[3:])
                except Exception as e:
                    probs=None
                    st.error("Model tidak dapat dimuat atau prediksi gagal. Periksa nama file dan kompatibilitas TensorFlow.")
                    st.exception(e)
            else:
                st.info("Tekan Analisis gambar untuk melihat hasil.")
        if probs is not None and show_heat:
            title("Visualisasi Grad-CAM","Warna hangat menunjukkan kontribusi relatif lebih tinggi terhadap prediksi.")
            try:
                fig=plot_heat(img,explain(load_model(selected),img,selected,idx))
                fig.patch.set_alpha(0)
                st.pyplot(fig)
                plt.close(fig)
            except Exception as e:
                st.warning("Prediksi tersedia, tetapi Grad-CAM belum berhasil untuk model ini.")
                st.exception(e)
    cards([("01","Unggah foto","Pilih foto yang terang, fokus, dan diambil dari dekat."),("02","Analisis AI","Model menghitung probabilitas untuk 10 kondisi."),("03","Periksa hasil","Pastikan area hangat Grad-CAM jatuh pada kelainan kulit.")])

st.markdown('<div class="foot">Untuk pembelajaran dan pendukung keputusan, bukan pengganti diagnosis dokter hewan. Model hanya dilatih pada 10 kelas.</div>',unsafe_allow_html=True)
