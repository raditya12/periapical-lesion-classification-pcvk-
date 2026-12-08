# Klasifikasi Lesion Periapikal — Proyek Akhir PCVK

Klasifikasi citra radiografi periapikal ke dalam dua kelas (**lesion** vs **healthy**) menggunakan
pengolahan citra klasik + machine learning: CLAHE, segmentasi Otsu, fitur GLCM/LBP, lalu SVM & Random Forest.

**Kelompok 1 · TI3E**
Mata Kuliah Pengolahan Citra dan Visi Komputer (PCVK)

---

## Dataset

**Lesion_Dataset** — Periapical Radiographs for Lesion Classification

- Sumber: Zenodo, DOI [10.5281/zenodo.18824283](https://doi.org/10.5281/zenodo.18824283)
- Lisensi: CC BY 4.0
- Isi: 2.285 citra grayscale TIFF — 1.192 lesion / 1.093 healthy — 1.295 pasien
- Dataset **tidak disertakan** di repo ini (±470 MB). Unduh dari Zenodo, lalu letakkan di Google Drive:

```
MyDrive/
└── Lesion_Dataset/
    ├── lesion/          (1.192 file .TIF)
    └── healthy_root/    (1.093 file .TIF)
```

---

## Notebook

Semua notebook berada di root repo dan bersifat **mandiri** — masing-masing bisa dijalankan sendiri
di Google Colab tanpa bergantung pada notebook lain.

| Notebook | Tahap | Isi |
|---|---|---|
| `00_Verifikasi_Dataset.ipynb` | Verifikasi | Cek dataset di Drive + hitung jumlah citra per kelas |
| `01_Proyek_Akhir_PCVK.ipynb` | **Master** | Pipeline lengkap: EDA → split → praproses → segmentasi → fitur → 8 skenario → evaluasi → simpan model |
| `01a_Dataset_Praproses.ipynb` | Dataset & Praproses | EDA, split per pasien, fungsi `preprocess`, analisis praproses (5 metrik, rata-rata 15 citra, pembanding dengan/tanpa CLAHE & Gaussian) |
| `01b_Segmentasi_ROI.ipynb` | Segmentasi & ROI | Otsu, morfologi, penentuan area gigi & apex, crop ROI 220×200, uji massal statistik apex |
| `01c_Ekstraksi_Fitur.ipynb` | Ekstraksi Fitur | GLCM, LBP, fitur bentuk, agregasi max, analisis separabilitas & cek fitur mati, ekstraksi massal |
| `01d_Klasifikasi_Evaluasi.ipynb` | Klasifikasi & Evaluasi | 8 skenario × SVM/RF, grafik, confusion matrix, kasus salah prediksi, feature importance |
| `Cek_Cache_Fitur.ipynb` | Utilitas | Verifikasi cache v4 lalu jalankan skenario dari cache (tidak butuh dataset .TIF) |
| `Eval_Apex_ROI.ipynb` | Evaluasi | Evaluasi kuantitatif kualitas apex & ROI (3 lapis pengukuran) |

> **Sumber kebenaran hasil** adalah `01_Proyek_Akhir_PCVK.ipynb`. Notebook per tahap menduplikasi
> fungsi prasyarat agar bisa didemokan secara mandiri.

---

## Pipeline

```
Citra radiografi periapikal (.TIF)
   │
   ├─ Praproses     : Grayscale → Resize 512×320 (INTER_AREA) → CLAHE (clipLimit 2.0, tile 8×8) → Gaussian 5×5 σ1
   ├─ Segmentasi/ROI: Otsu thresholding → closing(6) → opening(3) → area gigi (≥3% region) → apex → crop 220×200
   ├─ Ekstraksi     : GLCM (4 fitur, jarak [1,3], 4 sudut) + LBP (nri_uniform, 59 bin) + bentuk (4) = 67 dimensi
   ├─ Klasifikasi   : SVM (kernel RBF) vs Random Forest (500 pohon)
   └─ Evaluasi      : Accuracy, Sensitivity, Specificity, F1, AUC, Confusion Matrix
```

**Pembagian data per pasien** (GroupShuffleSplit 70/15/15) — bukan per citra. Alasannya: 114 pasien
memiliki citra di kedua kelas, sehingga split per citra akan menyebabkan *data leakage*.

**ROI berukuran tetap 220×200.** Bila kotak keluar batas citra, posisinya digeser (bukan dipotong)
agar fitur GLCM/LBP selalu dihitung dari jumlah piksel yang sama.

---

## Hasil

Diuji pada **345 citra test** yang belum pernah dilihat model:

| Konfigurasi | Accuracy | Sensitivity | Specificity | F1 | AUC |
|---|---|---|---|---|---|
| **CLAHE + Whole + LBP + SVM** | **73,6%** | **79,6%** | 67,1% | 76,0% | **0,815** |
| CLAHE + Whole + GLCM+LBP+bentuk + SVM | 72,2% | 75,7% | 68,3% | 74,1% | 0,801 |
| Tanpa CLAHE + Whole + gabungan + SVM | 71,0% | 81,2% | 59,8% | 74,6% | 0,769 |
| CLAHE + ROI + gabungan + SVM | 67,5% | 82,9% | 50,6% | 72,8% | 0,727 |
| GLCM saja (SVM) | 55,1% | 56,4% | 53,7% | 56,8% | 0,567 |

**Temuan utama**
1. **CLAHE bermanfaat** (+1,2 poin accuracy dibanding tanpa CLAHE; AUC 0,769 → 0,801).
2. **ROI otomatis di sekitar apex lebih rendah** dari whole-image — crop membuang konteks global.
3. **LBP (59 fitur) lebih kuat dari GLCM (4 fitur)** pada dataset ini.
4. **SVM konsisten mengalahkan Random Forest** di seluruh 8 pasangan skenario.

---

## Evaluasi Apex & ROI

Pengukuran pada seluruh **2.285 citra (3.620 region)**:

| Metrik | Hasil |
|---|---|
| Citra gagal total (fallback) | 0 — pipeline tidak pernah gagal |
| Ukuran crop | 100% berukuran 220×200 |
| Kepadatan jaringan gigi dalam ROI | median 39% |
| Jarak apex ke jaringan terang | median 11,4 px |
| Apex jatuh di ujung kiri region | 54% |

**Keterbatasan yang dinyatakan:** metrik di atas mengukur konsistensi geometris, bukan kebenaran
anatomis. Klaim "apex tepat" memerlukan anotasi apex oleh dokter gigi sebagai ground truth.
Protokol yang disarankan mengikuti A4 (Peng 2025): ROI ditandai manual oleh dokter gigi, diverifikasi
radiolog kedua, dan reprodusibilitasnya diuji dengan ICC dari penandaan ulang setelah 2 minggu.

Pendekatan pemisahan gigi dari tulang (watershed, region growing, prior bentuk) sudah diuji dan
**belum berhasil secara andal** — konsisten dengan literatur yang memakai ROI manual oleh pakar.

---

## Cara Menjalankan

1. Upload dataset ke Drive (lihat bagian Dataset di atas).
2. Buka notebook di Google Colab — **Runtime → Change runtime type → CPU** (tidak perlu GPU).
3. Jalankan `01_Proyek_Akhir_PCVK.ipynb` → **Runtime → Run all**.
4. Fitur hasil ekstraksi otomatis di-cache ke `MyDrive/proyek_pcvk_cache/` sehingga run berikutnya
   hanya butuh ±15 detik (bukan ±7 menit).

---

## Catatan Teknis

- **LBP `nri_uniform`, bukan `uniform`.** Dengan `P=8`, `method='uniform'` di scikit-image hanya
  menghasilkan 10 nilai (0–9); jika di-histogram ke 59 bin maka 49 bin selalu nol. Mode yang benar
  untuk 59 bin adalah `nri_uniform` — setelah diperbaiki tidak ada fitur mati dan akurasi naik.
- **Cache fitur berversi** (`CACHE_VERSION = 'v4'`). Bila cara ekstraksi berubah, naikkan versi agar
  cache lama otomatis diabaikan. Cache lama tidak perlu dihapus — hanya diabaikan.
- **Pemilihan model terbaik memakai AUC**, bukan sensitivity saja, karena sensitivity dapat
  digelembungkan dengan lebih sering menebak "lesion" (specificity ikut jatuh).
- **SMOTE tidak dipakai.** A4 (Peng 2025) menunjukkan SMOTE justru menurunkan AUC pada data uji
  (0,544 vs 0,758; p = 0,018).

---

## Referensi

1. Z. Can and E. Aydin, "Explainable CNN–Radiomics Fusion and Ensemble Learning for Multimodal Lesion
   Classification in Dental Radiographs," *Diagnostics*, vol. 15, no. 16, art. 1997, 2025.
   doi: 10.3390/diagnostics15161997
2. V. S. Kumar et al., "Machine learning in the detection of dental cyst, tumor, and abscess lesions,"
   *BMC Oral Health*, vol. 23, art. 833, 2023. doi: 10.1186/s12903-023-03571-1
3. R. Widyaningrum, E. I. Sela, R. Pulungan, and A. Septiarini, "Automatic Segmentation of Periapical
   Radiograph Using Color Histogram and Machine Learning for Osteoporosis Detection,"
   *International Journal of Dentistry*, vol. 2023, art. 6662911, 2023. doi: 10.1155/2023/6662911
4. M. Peng, B. Yu, J. Hu, X. Xie, and J. He, "Radiomics-based classification of pediatric dental trauma
   in periapical radiographs: a preliminary study," *BMC Medical Imaging*, vol. 25, art. 336, 2025.
   doi: 10.1186/s12880-025-01877-w
5. Z. Can, "Lesion_Dataset: Periapical Radiographs for Lesion Classification (Version 1.0) [Data set],"
   Zenodo, 2026. doi: 10.5281/zenodo.18824283

---

## Lisensi & Etika

Kode dalam repo ini bebas digunakan untuk keperluan akademik. Dataset mengikuti lisensi **CC BY 4.0**
dari Zenodo dan wajib disitasi. Sistem ini adalah **prototipe akademik / alat bantu skrining**,
bukan alat diagnosis medis — keputusan klinis tetap di tangan dokter gigi.
