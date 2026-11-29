"""Sistem inferensi Fuzzy (Mamdani) untuk status kantuk dari keluaran LSTM.

Masukan : prob_tertutup (probabilitas mata tertutup dari LSTM, 0..1)
          perclos       (proporsi waktu "tertutup" dalam jendela terakhir, 0..1)
Keluaran: skor kantuk 0..100 -> Awake / Transition / Drowsiness Indication
Hanya memakai NumPy, sehingga bisa dipakai langsung oleh dashboard Streamlit.
Bukan alat diagnosis medis.
"""
import numpy as np

FS_DEFAULT = 128
JENDELA_DETIK = 2.0
THRESHOLD = 0.5

LABEL_INPUT = ('Rendah', 'Sedang', 'Tinggi')
LABEL_OUTPUT = ('Awake', 'Transition', 'Drowsiness Indication')

MF_INPUT = {
    'Rendah': ('trap', 0.0, 0.0, 0.2, 0.5),
    'Sedang': ('tri', 0.2, 0.5, 0.8),
    'Tinggi': ('trap', 0.5, 0.8, 1.0, 1.0),
}
MF_OUTPUT = {
    'Awake': ('trap', 0.0, 0.0, 25.0, 50.0),
    'Transition': ('tri', 25.0, 50.0, 75.0),
    'Drowsiness Indication': ('trap', 50.0, 75.0, 100.0, 100.0),
}

# aturan: (label prob_tertutup, label perclos, label keluaran)
ATURAN = [
    ('Rendah', 'Rendah', 'Awake'),
    ('Rendah', 'Sedang', 'Awake'),
    ('Rendah', 'Tinggi', 'Transition'),
    ('Sedang', 'Rendah', 'Transition'),
    ('Sedang', 'Sedang', 'Transition'),
    ('Sedang', 'Tinggi', 'Drowsiness Indication'),
    ('Tinggi', 'Rendah', 'Transition'),
    ('Tinggi', 'Sedang', 'Drowsiness Indication'),
    ('Tinggi', 'Tinggi', 'Drowsiness Indication'),
]

Z = np.linspace(0.0, 100.0, 401)          # alam semesta keluaran (langkah 0,25)


def trapmf(x, a, b, c, d):
    """Fungsi keanggotaan trapesium; a==b atau c==d menjadi 'bahu'."""
    x = np.asarray(x, dtype=float)
    naik = np.ones_like(x) if b == a else np.clip((x - a) / (b - a), 0.0, 1.0)
    turun = np.ones_like(x) if d == c else np.clip((d - x) / (d - c), 0.0, 1.0)
    return np.minimum(naik, turun)


def mf(definisi, x):
    jenis, *p = definisi
    if jenis == 'trap':
        return trapmf(x, *p)
    return trapmf(x, p[0], p[1], p[1], p[2])          # segitiga = trapesium tanpa bagian datar


MU_OUT = np.stack([mf(MF_OUTPUT[l], Z) for l in LABEL_OUTPUT])    # (3, len(Z))


def hitung_perclos(prob, fs=FS_DEFAULT, jendela_detik=JENDELA_DETIK, thr=THRESHOLD):
    """Proporsi sampel 'tertutup' (prob >= thr) dalam jendela terakhir (hanya masa lalu)."""
    b = (np.asarray(prob, dtype=float) >= thr).astype(float)
    w = int(round(jendela_detik * fs))
    c = np.cumsum(np.insert(b, 0, 0.0))
    akhir = np.arange(1, len(b) + 1)
    awal = np.maximum(0, akhir - w)
    return (c[akhir] - c[awal]) / (akhir - awal)


def fuzzifikasi(x):
    x = np.clip(np.atleast_1d(np.asarray(x, dtype=float)), 0.0, 1.0)
    return {l: mf(MF_INPUT[l], x) for l in LABEL_INPUT}


def inferensi(derajat_p, derajat_q):
    """AND = min, lalu per himpunan keluaran diambil kekuatan aturan terbesar (max)."""
    n = len(derajat_p[LABEL_INPUT[0]])
    alpha = np.zeros((n, len(LABEL_OUTPUT)))
    kekuatan = np.zeros((n, len(ATURAN)))
    for i, (lp, lq, lo) in enumerate(ATURAN):
        k = np.minimum(derajat_p[lp], derajat_q[lq])
        kekuatan[:, i] = k
        j = LABEL_OUTPUT.index(lo)
        alpha[:, j] = np.maximum(alpha[:, j], k)
    return alpha, kekuatan


def agregat(alpha_baris):
    """Bentuk gabungan keluaran untuk satu sampel: max dari MF yang dipotong."""
    a = np.asarray(alpha_baris, dtype=float).reshape(-1)
    return np.max(np.minimum(a[:, None], MU_OUT), axis=0)


def defuzzifikasi(alpha, ukuran_chunk=1500):
    """Centroid dari bentuk gabungan; 50 kalau tidak ada aturan yang menyala."""
    skor = np.empty(len(alpha))
    for a in range(0, len(alpha), ukuran_chunk):
        al = alpha[a:a + ukuran_chunk]
        ag = np.max(np.minimum(al[:, :, None], MU_OUT[None, :, :]), axis=1)
        luas = ag.sum(axis=1)
        skor[a:a + ukuran_chunk] = np.where(
            luas > 0, (ag * Z).sum(axis=1) / np.maximum(luas, 1e-12), 50.0)
    return skor


def keputusan(skor):
    """Label dengan derajat tertinggi pada skor; seri -> status yang lebih berat."""
    skor = np.atleast_1d(np.asarray(skor, dtype=float))
    mu = np.stack([mf(MF_OUTPUT[l], skor) for l in LABEL_OUTPUT], axis=1)
    idx = (len(LABEL_OUTPUT) - 1) - np.argmax(mu[:, ::-1], axis=1)
    label = np.array(LABEL_OUTPUT)[idx]
    keyakinan = mu[np.arange(len(mu)), idx]
    return label, keyakinan, idx


def infer(prob, perclos):
    """Satu atau banyak sampel -> dict hasil (skor, label, keyakinan, rincian)."""
    p = np.atleast_1d(np.asarray(prob, dtype=float))
    q = np.atleast_1d(np.asarray(perclos, dtype=float))
    assert p.shape == q.shape, 'prob dan perclos harus sama panjang'
    dp, dq = fuzzifikasi(p), fuzzifikasi(q)
    alpha, kekuatan = inferensi(dp, dq)
    skor = defuzzifikasi(alpha)
    label, keyakinan, idx = keputusan(skor)
    return dict(skor=skor, label=label, indeks=idx, keyakinan=keyakinan, alpha=alpha,
                kekuatan_aturan=kekuatan, derajat_prob=dp, derajat_perclos=dq)


def jalankan_stream(prob, fs=FS_DEFAULT, jendela_detik=JENDELA_DETIK, thr=THRESHOLD):
    """Deret probabilitas LSTM -> PERCLOS -> keputusan fuzzy untuk tiap waktu."""
    q = hitung_perclos(prob, fs, jendela_detik, thr)
    hasil = infer(prob, q)
    hasil['perclos'] = q
    hasil['prob'] = np.asarray(prob, dtype=float)
    return hasil


def konfigurasi():
    """Seluruh pengaturan sistem dalam bentuk yang bisa disimpan ke JSON."""
    return dict(mf_input={k: list(v) for k, v in MF_INPUT.items()},
                mf_output={k: list(v) for k, v in MF_OUTPUT.items()},
                aturan=[list(a) for a in ATURAN],
                operator_and='min', agregasi='max', defuzzifikasi='centroid',
                grid_keluaran=[float(Z[0]), float(Z[-1]), int(len(Z))],
                jendela_perclos_detik=JENDELA_DETIK, threshold=THRESHOLD, fs=FS_DEFAULT,
                keputusan='derajat tertinggi pada skor; seri -> status lebih berat')
