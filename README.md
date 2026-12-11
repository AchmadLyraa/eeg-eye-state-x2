# Intelligent EEG Eye-State Monitoring

Hybrid Intelligent System: **GA - PSO - LSTM - Fuzzy Logic - Streamlit**
Tugas Besar Kecerdasan Buatan (TE2514031), Kelas X, Kelompok X2, Institut Teknologi Kalimantan, Gasal 2026/2027.

> Proyek pembelajaran. Hasilnya **bukan diagnosis medis**.

**URL dashboard:** [Streamlit Dashboard](https://eeg-eye-state-x2-hsrt4eqo8qrguemfp6ry7v.streamlit.app/)

## Anggota
| NIM | Nama |
|---|---|
| 10231001 | Achmad Bayhaqi |
| 17231024 | Inka Niq Masuru |
| 17231018 | Gabriella Kala Lembang |

## Ringkasan
Memprediksi mata terbuka atau tertutup dari sinyal EEG 14 channel (dataset EEG Eye State, UCI ID 264).
Pipeline: Dataset UCI -> preprocessing -> GA (seleksi channel) -> PSO (hyperparameter LSTM) -> LSTM -> Fuzzy
(Awake / Transition / Drowsiness Indication) -> dashboard Streamlit.

Lima eksperimen pembanding: A baseline, B GA + LSTM, C PSO + LSTM, D GA + PSO + LSTM, E D + Fuzzy.

## Struktur repo
- `app.py`: pintu masuk dashboard (8 halaman)
- `src/fuzzy_sistem.py`: sistem inferensi Fuzzy (Mamdani, NumPy)
- `src/inferensi.py`: scaler, window, LSTM (NumPy), pipeline LSTM -> Fuzzy
- `src/halaman.py`: halaman dashboard
- `artifacts/`: model final (`model_final.keras`), bobot (`lstm_final.npz`), scaler, hasil GA, PSO, training, evaluasi, fuzzy
- `data/`: dataset dan contoh data test
- `notebooks/`: notebook Google Colab (seluruh eksperimen)

## Mapping Halaman Streamlit
Kuncinya: halaman Streamlit **tidak membaca output sel notebook**. Ia membaca file hasil yang disimpan tiap bab, lalu disalin ke folder `repo/artifacts` dan `repo/data` di Bab 9.2. Berikut petanya.

| Halaman Streamlit | File yang dibaca | Dihasilkan di |
|---|---|---|
| 1. Project Overview | `eeg_eye_state.csv`, `config_prep.json`, `bab7_result_penuh.json` (angka ringkasan test) | Bab 2.1, Bab 3, Bab 7 |
| 2. Dataset Explorer | `eeg_eye_state.csv`, `config_prep.json` | Bab 2.1 (CSV) dan Bab 3 (config). Grafik digambar ulang langsung oleh Streamlit, bukan gambar dari notebook. Isinya setara Bab 2 |
| 3. GA Optimization | `ga_result_penuh.json`, `ga_history_penuh.csv`, `config_prep.json` (nama channel) | **Bab 4** (disimpan di 4.9) |
| 4. PSO Optimization | `pso_result_penuh.json`, `pso_history_penuh.csv` | **Bab 5** (disimpan di 5.8) |
| 5. Neural Network | `config_model_final.json`, `bab6_result_penuh.json`, `bab6_history_penuh.csv`, `bab7_result_penuh.json`, plus bobot model lewat `lstm_final.npz` | **Bab 6** (training), sebagian angka dari Bab 7 |
| 6. Fuzzy Inference | `fuzzy_result_penuh.json` dan modul `fuzzy_sistem.py` | **Bab 8** (disimpan di 8.10) |
| 7. Prediction / Simulation | `contoh_test.csv` (atau CSV unggahan user), `config_prep.json`, dan mesin inferensi: `lstm_final.npz`, `scaler.json`, `config_model_final.json`, `fuzzy_sistem.py` | `contoh_test.csv` dibuat di Bab 9.2 dari bagian test CSV Bab 2. Bobot dan scaler diekspor di 9.2 dari Bab 6 dan Bab 3 |
| 8. Model Comparison | `bab6_result_penuh.json`, `bab7_result_penuh.json` | Bab 6 dan **Bab 7** (evaluasi test) |

Ringkasnya:
1. Bab 3 menghasilkan `data_prep.npz`, `scaler.joblib`, dan `config_prep.json`.
2. Bab 4 menghasilkan `ga_result`, lalu dibaca Bab 5 (mask channel).
3. Bab 5 menghasilkan `pso_result`, lalu dibaca Bab 6 (hyperparameter).
4. Bab 6 menghasilkan `model_final.keras`.
5. Bab 7 membuka test set dan menghasilkan `bab7_result`.
6. Bab 8 menghasilkan `fuzzy_*`.
7. Bab 9 menyalin semuanya ke repo, menulis kode `app.py` dan `halaman.py`, lalu dijalankan sebagai Streamlit.

