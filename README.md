# SwineDerm AI — Klasifikasi Kondisi Kulit Babi

Proyek Ujian Akhir Praktikum Machine Learning — Universitas Muhammadiyah Malang

## Daftar Isi
- [Gambaran Umum](#gambaran-umum)
- [Dataset](#dataset)
- [Arsitektur Model](#arsitektur-model)
- [Perbandingan Performa](#perbandingan-performa)
- [Fitur Utama](#fitur-utama)
- [Instalasi](#instalasi)
- [Cara Penggunaan](#cara-penggunaan)
- [Hasil dan Analisis](#hasil-dan-analisis)
- [Demo Aplikasi](#demo-aplikasi)
- [Struktur Proyek](#struktur-proyek)
- [Teknologi](#teknologi)
- [Pengembang](#pengembang)

## Gambaran Umum

SwineDerm AI merupakan aplikasi berbasis web untuk mengklasifikasikan kondisi kulit babi berdasarkan citra. Proyek ini membandingkan Convolutional Neural Network (CNN) dan MobileNetV2 menggunakan transfer learning. Model terbaik berdasarkan akurasi data uji adalah MobileNetV2. Aplikasi dibangun menggunakan Streamlit dan menyediakan visualisasi Grad-CAM untuk membantu memahami area gambar yang berkontribusi terhadap prediksi.

Tujuan proyek:
- Mengklasifikasikan gambar ke dalam 10 kelas kondisi kulit babi.
- Membandingkan performa CNN dan MobileNetV2.
- Mengimplementasikan model pada aplikasi web interaktif.
- Menyediakan visualisasi interpretasi model melalui Grad-CAM.

## Dataset

Dataset: Pig Skin Disease, diunggah ke Google Colab dalam file `Pig Skin Disease.v4i.folder.zip`. Tautan sumber asli belum dicantumkan.

| Keterangan | Jumlah |
|---|---:|
| Gambar awal | 6.999 |
| Gambar setelah pembersihan | 6.941 |
| Training | 4.858 |
| Validation | 1.041 |
| Testing | 1.042 |
| Jumlah kelas | 10 |

Pembersihan dilakukan berdasarkan hash file. Terdapat 54 kelompok duplikat dan 4 kelompok dengan label berbeda. Kelompok berlabel konflik dikeluarkan, kemudian dataset dibagi ulang secara stratified dengan proporsi 70:15:15.

### Daftar kelas
1. Healthy (sehat)
2. Bacterial Erysipelas
3. Greasy Pig Disease
4. Environmental Dermatitis
5. Environmental Sunburn
6. Pityriasis Rosea
7. Ringworm
8. Parasitic Mange
9. Foot and Mouth Disease
10. Swinepox

### Distribusi dan contoh gambar

![Distribusi dataset](assets/distribusi_dataset.png)
![Contoh gambar setiap kelas](assets/contoh_gambar.png)

## Arsitektur Model

### 1. CNN
CNN dibangun dari awal menggunakan TensorFlow/Keras dengan lapisan konvolusi, max pooling, dan rescaling piksel. Model mempelajari pola gambar langsung dari dataset.

### 2. MobileNetV2
MobileNetV2 menggunakan bobot pralatih ImageNet. Bagian dasar model dibekukan pada tahap transfer learning dan bagian klasifikasi dilatih menggunakan dataset kulit babi.

Konfigurasi:
- Ukuran gambar: 224 × 224 piksel
- Batch size: 32
- Maksimal epoch: 30
- Early stopping: patience 5
- Jumlah kelas: 10

## Perbandingan Performa

Hasil evaluasi pada 1.042 gambar data uji (precision, recall, dan F1-score menggunakan rata-rata macro):

| Model | Akurasi | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| CNN | 39,92% | 42,32% | 39,96% | 38,94% |
| **MobileNetV2** | **72,17%** | **72,37%** | **72,18%** | **72,14%** |

![Perbandingan model](assets/perbandingan_model.png)

## Fitur Utama

- Unggah gambar JPG, JPEG, PNG, atau WEBP.
- Pilihan model CNN dan MobileNetV2.
- Prediksi kelas kondisi kulit babi.
- Tampilan skor prediksi dan visualisasi hasil.
- Grad-CAM untuk interpretasi prediksi.
- Katalog 10 kondisi kulit.
- Panduan pengambilan foto.
- Dokumentasi aplikasi.

## Instalasi

### Persyaratan
- Python 3.11 atau 3.12 (rekomendasi README awal proyek).
- Model `cnn_model.keras` dan `mobilenetv2_model.keras` pada folder `models/`.
- Dependency pada `requirements.txt`.

### 1. Buka folder proyek di VS Code

### 2. Buat virtual environment

```bash
python -m venv .venv
```

### 3. Aktifkan virtual environment (Windows)

Command Prompt:

```bat
.venv\Scripts\activate
```

PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Instal dependency

```bash
python -m pip install -r requirements.txt
```

Jika aktivasi bermasalah pada Windows:

```bat
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Cara Penggunaan

Jalankan aplikasi:

```bash
python -m streamlit run app.py
```

Atau tanpa aktivasi virtual environment pada Windows:

```bat
.venv\Scripts\python.exe -m streamlit run app.py
```

1. Buka aplikasi pada browser (biasanya `http://localhost:8501`).
2. Masuk ke menu Analisis Gambar.
3. Unggah foto kulit babi.
4. Pilih model yang tersedia.
5. Klik Analisis gambar.
6. Amati hasil prediksi dan visualisasi interpretasi yang tersedia.

## Hasil dan Analisis

MobileNetV2 memperoleh akurasi 72,17%, lebih tinggi sekitar 32,25 poin persentase dibandingkan CNN dengan akurasi 39,92%. Hasil ini menunjukkan keunggulan transfer learning pada eksperimen ini. Namun, performa antar kelas masih berbeda. Sebagai contoh, MobileNetV2 memiliki F1-score 0,91 pada kelas Healthy dan 0,55 pada Greasy Pig Disease.

### Grafik training

![Training CNN](assets/training_cnn.png)
![Training MobileNetV2](assets/training_mobilenetv2.png)

### Confusion matrix

![Confusion matrix CNN](assets/confusion_matrix_cnn.png)
![Confusion matrix MobileNetV2](assets/confusion_matrix_mobilenetv2.png)

### Grad-CAM

Grad-CAM menghasilkan heatmap untuk menunjukkan area citra yang berkontribusi terhadap prediksi. Heatmap merupakan alat interpretasi, bukan bukti medis.

![Contoh Grad-CAM notebook](assets/gradcam.png)

Keterbatasan: evaluasi menggunakan satu pembagian dataset; hasil belum membuktikan generalisasi ke kondisi lapangan. Aplikasi tidak menggantikan diagnosis dokter hewan.

## Demo Aplikasi

Tautan live demo: belum dicantumkan (akan diperbarui setelah deployment).

## Struktur Proyek

```text
pig_skin_disease_web/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── models/
│   ├── cnn_model.keras
│   └── mobilenetv2_model.keras
├── assets/
│   └── gambar dokumentasi
└── source_code/
    └── notebook training (.ipynb)
```

Folder `assets/` dan `source_code/` merupakan tambahan dokumentasi yang perlu disalin ke proyek sebelum upload. Model diabaikan Git secara default oleh `.gitignore` awal; untuk deployment perlu strategi penyimpanan model yang sesuai.

## Teknologi

- Python
- TensorFlow / Keras
- Streamlit
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Pillow
- Google Colab

## Pengembang

Proyek Ujian Akhir Praktikum Machine Learning — Program Studi Informatika, Universitas Muhammadiyah Malang.
