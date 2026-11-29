"""Inferensi untuk dashboard: scaler, window, LSTM (murni NumPy), dan pipeline ke Fuzzy.

LSTM dijalankan dengan NumPy memakai bobot dari model Keras final, sehingga dashboard
tidak membutuhkan TensorFlow (ringan, cepat dimuat, aman untuk batas memori hosting gratis).
Kesetaraan dengan Keras diuji di notebook (Bab 9.4).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from src import fuzzy_sistem as fz

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / 'artifacts'


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def lstm_maju(x, W, U, b):
    """x: (N, T, F) -> keadaan tersembunyi terakhir (N, unit). Urutan gerbang Keras: i, f, c, o."""
    n, langkah, _ = x.shape
    h = np.zeros((n, U.shape[0]))
    c = np.zeros_like(h)
    for t in range(langkah):
        z = x[:, t, :] @ W + h @ U + b
        i, f, g, o = np.split(z, 4, axis=1)
        c = sigmoid(f) * c + sigmoid(i) * np.tanh(g)
        h = sigmoid(o) * np.tanh(c)
    return h


class MesinEEG:
    """Scaler + window + LSTM final (NumPy)."""

    def __init__(self, art=ART):
        art = Path(art)
        with open(art / 'config_model_final.json', encoding='utf-8') as f:
            self.cfg = json.load(f)
        with open(art / 'scaler.json', encoding='utf-8') as f:
            sc = json.load(f)
        with open(art / 'config_prep.json', encoding='utf-8') as f:
            prep = json.load(f)
        w = np.load(art / 'lstm_final.npz')

        self.fitur = list(self.cfg['fitur'])
        self.mask = np.array(self.cfg['mask'], dtype=int)
        self.idx = np.flatnonzero(self.mask)
        self.channel = [self.fitur[i] for i in self.idx]
        self.seq_len = int(self.cfg['hyperparameter']['seq_len'])
        self.units = int(self.cfg['hyperparameter']['units'])
        self.threshold = float(self.cfg['threshold'])
        self.mean = np.array(sc['mean'], dtype=float)
        self.scale = np.array(sc['scale'], dtype=float)
        self.clip_lower = np.array(prep['clip_bawah'], dtype=float)
        self.clip_upper = np.array(prep['clip_atas'], dtype=float)
        self.W, self.U, self.b = w['W'].astype(float), w['U'].astype(float), w['b'].astype(float)
        self.Wd, self.bd = w['Wd'].astype(float), w['bd'].astype(float)

        k, u = len(self.idx), self.units
        assert self.W.shape == (k, 4 * u) and self.U.shape == (u, 4 * u) and self.b.shape == (4 * u,)
        assert self.Wd.shape == (u, 1) and len(self.mean) == len(self.fitur) == len(self.scale)
        assert len(self.clip_lower) == len(self.clip_upper) == len(self.fitur)

    def jumlah_parameter(self):
        k, u = len(self.idx), self.units
        lstm = 4 * (u * (k + u) + u)
        dense = u + 1
        return dict(lstm=lstm, dense=dense, total=lstm + dense)

    def skala(self, X):
        X = np.asarray(X, dtype=float)
        X = np.clip(X, self.clip_lower, self.clip_upper)
        return (X - self.mean) / self.scale

    def prediksi(self, X):
        """X: (n, jumlah_fitur) data mentah, urutan kolom = self.fitur.

        Mengembalikan probabilitas mata tertutup (n,). Baris-baris awal yang belum punya
        window penuh (seq_len - 1 baris pertama) bernilai NaN.
        """
        Xs = self.skala(X)[:, self.idx]
        n, T = len(Xs), self.seq_len
        prob = np.full(n, np.nan)
        if n < T:
            return prob
        w = np.transpose(sliding_window_view(Xs, T, axis=0), (0, 2, 1))     # (n-T+1, T, k)
        hasil = np.empty(len(w))
        for a in range(0, len(w), 2048):
            h = lstm_maju(w[a:a + 2048], self.W, self.U, self.b)
            hasil[a:a + 2048] = sigmoid(h @ self.Wd + self.bd).ravel()
        prob[T - 1:] = hasil
        return prob


def validasi_csv(df, fitur):
    """Mengembalikan (array data mentah, pesan_error). Salah satunya selalu None."""
    kurang = [c for c in fitur if c not in df.columns]
    if kurang:
        return None, f'Kolom berikut tidak ditemukan di CSV: {kurang}'
    X = df[fitur].apply(pd.to_numeric, errors='coerce')
    if X.isnull().any().any():
        return None, 'Ada sel kosong atau bukan angka pada kolom channel EEG.'
    return X.to_numpy(dtype=float), None


def jalankan_pipeline(mesin, X, fs=128, jendela_detik=fz.JENDELA_DETIK):
    """Data EEG mentah -> probabilitas LSTM -> PERCLOS -> keputusan Fuzzy, untuk tiap baris."""
    prob = mesin.prediksi(X)
    sah = ~np.isnan(prob)
    out = pd.DataFrame({'waktu_detik': np.arange(len(X)) / fs, 'prob_tertutup': prob})
    out['kelas_LSTM'] = np.where(sah, (np.nan_to_num(prob) >= mesin.threshold).astype(int), -1)
    out['perclos'] = np.nan
    out['skor_kantuk'] = np.nan
    out['keyakinan_fuzzy'] = np.nan
    out['status'] = ''
    if sah.any():
        r = fz.jalankan_stream(prob[sah], fs=fs, jendela_detik=jendela_detik, thr=mesin.threshold)
        out.loc[sah, 'perclos'] = r['perclos']
        out.loc[sah, 'skor_kantuk'] = r['skor']
        out.loc[sah, 'keyakinan_fuzzy'] = r['keyakinan']
        out.loc[sah, 'status'] = r['label']
    return out


def metrik_biner(y, pred):
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    presisi = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * presisi * recall / (presisi + recall) if presisi + recall else 0.0
    return dict(accuracy=(tp + tn) / max(1, len(y)), precision=presisi, recall=recall,
                f1=f1, tp=tp, fp=fp, fn=fn, tn=tn)
