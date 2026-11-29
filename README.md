# Intelligent EEG Eye-State Monitoring

Hybrid Intelligent System: **GA - PSO - LSTM - Fuzzy Logic - Streamlit**
Tugas Besar Kecerdasan Buatan (TE2514031), Kelas X, Kelompok X2, Institut Teknologi Kalimantan, Gasal 2026/2027.

> Proyek pembelajaran. Hasilnya **bukan diagnosis medis**.

**URL dashboard:** (isi setelah deploy)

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

## Menjalankan secara lokal
