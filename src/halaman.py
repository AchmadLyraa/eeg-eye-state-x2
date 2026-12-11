"""Halaman-halaman dashboard Streamlit (8 halaman sesuai ketentuan tugas besar)."""
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src import fuzzy_sistem as fz
from src.inferensi import MesinEEG, jalankan_pipeline, metrik_biner, validasi_csv

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / 'artifacts'
DATA = ROOT / 'data'
MODE = 'penuh'
FS = 128
WARNA_STATUS = ['#54A24B', '#F2C14E', '#E45756']
PERINGATAN = ('Proyek ini dibuat untuk pembelajaran. Hasilnya bukan diagnosis medis and tidak boleh '
              'dipakai untuk keputusan kesehatan atau keselamatan.')
ANGGOTA = [
    {'NIM': '10231001', 'Nama': 'Achmad Bayhaqi'},
    {'NIM': '17231024', 'Nama': 'Inka Niq Masuru'},
    {'NIM': '17231018', 'Nama': 'Gabriella Kala Lembang'},
]


# ---------------------------------------------------------------- utilitas
@st.cache_data
def muat_json(nama):
    with open(ART / nama, encoding='utf-8') as f:
        return json.load(f)


@st.cache_data
def muat_csv(nama, folder='artifacts'):
    return pd.read_csv((DATA if folder == 'data' else ART) / nama)


@st.cache_resource
def muat_mesin():
    return MesinEEG(ART)


def tampil(fig):
    st.pyplot(fig)
    plt.close(fig)


def tabel_dict(d, kolom='nilai'):
    return pd.Series({str(k): str(v) for k, v in d.items()}).to_frame(kolom)


def gambar_confusion(ax, tn, fp, fn, tp, judul):
    cm = np.array([[tn, fp], [fn, tp]])
    ax.imshow(cm, cmap='Blues')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha='center', va='center',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['pred terbuka', 'pred tertutup'], fontsize=8)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['asli terbuka', 'asli tertutup'], fontsize=8)
    ax.set_title(judul, fontsize=9)


# ---------------------------------------------------------------- 1. overview
def overview():
    df = muat_csv('eeg_eye_state.csv', 'data')
    cfg = muat_json('config_prep.json')
    res7 = muat_json(f'bab7_result_{MODE}.json')
    perb = pd.DataFrame(res7['perbandingan']).set_index('eksperimen')

    st.title('Intelligent EEG Eye-State Monitoring')
    st.caption('Hybrid Intelligent System: GA - PSO - LSTM - Fuzzy Logic - Streamlit')
    st.warning(PERINGATAN)

    kiri, kanan = st.columns([3, 2])
    with kiri:
        st.subheader('Mata kuliah dan kelompok')
        st.markdown('**Tugas Besar Kecerdasan Buatan** (TE2514031), Kelas X, Kelompok X2, '
                    'Institut Teknologi Kalimantan, Gasal 2026/2027. '
                    'Pengampu: Happy Aprillia, S.ST., M.T., M.Eng., Ph.D.')
        st.table(pd.DataFrame(ANGGOTA).set_index('NIM'))
        st.subheader('Problem')
        st.markdown(
            'Memprediksi apakah mata **terbuka** atau **tertutup** dari sinyal EEG 14 channel '
            '(klasifikasi biner pada data deret waktu), lalu mengubah probabilitas prediksi menjadi '
            'status **Awake / Transition / Drowsiness Indication** dengan Fuzzy Logic. '
            'Mata tertutup yang berkepanjangan dipakai sebagai indikator kantuk.')
    with kanan:
        st.subheader('Dataset')
        st.markdown('**EEG Eye State** (UCI Machine Learning Repository, ID 264): satu rekaman EEG kontinu '
                    'dari headset 14 channel, label 0 = mata terbuka, 1 = mata tertutup.')
        a, b = st.columns(2)
        a.metric('Baris', f'{len(df):,}')
        b.metric('Channel EEG', len(cfg['fitur']))
        a.metric('Durasi rekaman', f'{len(df) / FS:.0f} detik')
        b.metric('Mata tertutup', f"{df[cfg['target']].mean() * 100:.1f}%")

    st.subheader('Arsitektur hybrid')
     dot = r"""
    digraph G {
      rankdir=TB; nodesep=0.35; ranksep=0.8; pad=0.1;
      graph [bgcolor="transparent"];
      node [shape=box, style="rounded,filled", fillcolor="#EAF1FB", color="#4C78A8",
            fontname="Helvetica", fontsize=34, penwidth=2.5, margin="0.25,0.2",
            width=2.2, height=1.5];
      edge [color="#4C78A8", penwidth=3, arrowsize=1.3];
      a [label="1. Dataset UCI\nEEG Eye State"];
      b [label="2. Preprocessing\noutlier, split\nkronologis,\nscaler, window"];
      c [label="3. GA\nseleksi\nchannel"];
      d [label="4. PSO\nhyperparameter\nLSTM"];
      e [label="5. LSTM\nprobabilitas\ntertutup"];
      f [label="6. Fuzzy\nAwake / Transition /\nDrowsiness"];
      g [label="7. Dashboard\nStreamlit"];
      { rank=same; a; b; c; d; }
      { rank=same; g; f; e; }
      a -> b -> c -> d;
      d -> e;
      g -> f [dir=back];
      f -> e [dir=back];
    }
    """
    st.graphviz_chart(dot, width="stretch")

    st.subheader('Ringkasan hasil (test set)')
    d_row = perb.loc['D']
    m1, m2, m3, m4 = st.columns(4)
    f1_txt = f"{d_row['f1_test_mean']:.3f}"
    if pd.notna(d_row['f1_test_std']):
        f1_txt += f" ± {d_row['f1_test_std']:.3f}"
    m1.metric('F1 model final (D)', f1_txt)
    m2.metric('AUC (D)', f"{d_row['auc_test_mean']:.3f}")
    m3.metric('Channel terpilih GA', int(d_row['channel']))
    m4.metric('F1 acuan "selalu tertutup"', f"{res7['test']['f1_acuan_selalu_tertutup']:.3f}")
    st.caption('Angka dari data test yang hanya dibuka satu kali. Rinciannya ada di halaman Model Comparison.')


# ---------------------------------------------------------------- 2. dataset
def dataset():
    df = muat_csv('eeg_eye_state.csv', 'data')
    cfg = muat_json('config_prep.json')
    fitur, target = cfg['fitur'], cfg['target']

    st.header('Dataset Explorer')
    st.caption('EEG Eye State (UCI ID 264). Ini data mentah, sebelum preprocessing.')
    a, b, c, d = st.columns(4)
    a.metric('Baris', f'{len(df):,}')
    b.metric('Channel EEG', len(fitur))
    c.metric('Data kosong', int(df.isnull().sum().sum()))
    d.metric('Durasi (detik)', f'{len(df) / FS:.0f}')

    t_stat, t_miss, t_target, t_sinyal, t_kor = st.tabs(
        ['Statistik', 'Data kosong dan tipe', 'Distribusi target', 'Sinyal', 'Korelasi dan outlier'])

    with t_stat:
        st.dataframe(df[fitur].describe().T.round(2))
    with t_miss:
        info = pd.DataFrame({'tipe': df.dtypes.astype(str), 'kosong': df.isnull().sum(),
                             'nilai_unik': df.nunique()})
        st.dataframe(info)
    with t_target:
        tab = df[target].value_counts().sort_index()
        nama = {0: '0 = terbuka', 1: '1 = tertutup'}
        tab.index = [nama.get(int(i), str(i)) for i in tab.index]
        st.dataframe(pd.DataFrame({'jumlah': tab, 'persen': (tab / tab.sum() * 100).round(2)}))
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(tab.index, tab.values, color=['#4C78A8', '#E45756'][:len(tab)])
        ax.set_ylabel('jumlah baris')
        tampil(fig)
        st.caption('Kelas tidak 50:50, jadi accuracy saja tidak cukup; metrik utama proyek ini F1.')
    with t_sinyal:
        k = st.selectbox('Channel', fitur, key='ds_kanal')
        durasi = st.slider('Durasi tampilan (detik)', 3, 30, 12, key='ds_durasi')
        maks_mulai = max(1, int(len(df) / FS) - durasi)
        mulai = st.slider('Mulai dari detik ke-', 0, maks_mulai, 0)
        a0, b0 = mulai * FS, (mulai + durasi) * FS
        seg = df.iloc[a0:b0]
        t = np.arange(a0, a0 + len(seg)) / FS
        fig, ax = plt.subplots(figsize=(11, 3.4))
        ax.plot(t, seg[k], lw=0.8)
        ax.set_ylim(seg[k].quantile(0.001), seg[k].quantile(0.999))
        ax.fill_between(t, 0, 1, where=(seg[target].to_numpy() == 1), transform=ax.get_xaxis_transform(),
                        color='red', alpha=0.15)
        ax.set_xlabel('waktu (detik)')
        ax.set_ylabel(k)
        ax.set_title('Sinyal EEG (area merah = mata tertutup)', fontsize=10)
        tampil(fig)
    with t_kor:
        kor = df[fitur + [target]].corr(method='spearman')
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(kor.values, cmap='coolwarm', vmin=-1, vmax=1)
        ax.set_xticks(range(len(kor)))
        ax.set_xticklabels(kor.columns, rotation=90, fontsize=7)
        ax.set_yticks(range(len(kor)))
        ax.set_yticklabels(kor.index, fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title('Korelasi Spearman', fontsize=10)
        tampil(fig)
        st.caption('Korelasi rendah dengan target tidak berarti channel tidak berguna: LSTM memakai pola berurutan.')

        med = df[fitur].median()
        iqr = df[fitur].quantile(0.75) - df[fitur].quantile(0.25)
        jarak = (df[fitur] - med).abs() / iqr
        top = jarak.max(axis=1).nlargest(5).to_frame('skor_outlier')
        top['channel_pelaku'] = jarak.idxmax(axis=1)[top.index]
        st.markdown('**Lima baris paling ekstrem** (jarak ke median dalam satuan IQR). '
                    'Tiga di antaranya adalah outlier yang dibuang saat preprocessing.')
        st.dataframe(top.round(1))


# ---------------------------------------------------------------- 3. GA
def ga():
    r = muat_json(f'ga_result_{MODE}.json')
    h = muat_csv(f'ga_history_{MODE}.csv')
    fitur = muat_json('config_prep.json')['fitur']

    st.header('Genetic Algorithm: seleksi channel EEG')
    st.markdown('Setiap **chromosome** adalah vektor 14 bit (gene): 1 = channel dipakai, 0 = tidak. '
                '**Fitness** = F1 validation dari LSTM kecil dengan channel terpilih, ditambah penalti '
                'sangat kecil untuk jumlah channel (pemecah seri). GA mengulang selection, crossover, '
                'mutation, dan elitism selama beberapa generasi.')

    k1, k2 = st.columns(2)
    k1.subheader('Parameter GA')
    k1.dataframe(tabel_dict(r['ga_config']))
    ev = dict(r['eval_config'])
    ev['alpha (bobot F1)'] = r['alpha']
    ev['min_feat'] = r['min_feat']
    k2.subheader('Evaluasi fitness (LSTM kecil)')
    k2.dataframe(tabel_dict(ev))
    st.latex(r'\text{fitness} = \alpha \cdot F1_{val} + (1-\alpha)\left(1 - \frac{k}{14}\right)')
    with st.expander('Penjelasan rumus fitness'):
        st.markdown(
            '| Simbol | Artinya |\n'
            '|---|---|\n'
            '| **fitness** | Nilai satu kandidat channel di GA. Makin tinggi, makin menang |\n'
            '| **α (alpha)** | Bobot F1. Sisanya (1 − α) menjadi bobot bonus channel sedikit |\n'
            '| **F1_val** | Skor F1 LSTM di validation dengan channel kandidat itu |\n'
            '| **k** | Jumlah channel yang dipakai kandidat |\n'
            '| **14** | Total semua channel EEG |\n'
            '| **1 − k/14** | Bonus hemat channel: makin sedikit channel, makin besar bonusnya |\n'
        )
        alpha_ = float(r['alpha'])
        f1_ = float(r['f1_val'])
        k_ = int(r['jumlah_channel'])
        bagian_f1 = alpha_ * f1_
        bagian_bonus = (1 - alpha_) * (1 - k_ / len(fitur))
        st.markdown(
            f'**Contoh dari hasil terbaik** (α = {alpha_:g}, F1 validation = {f1_:.4f}, k = {k_}):\n\n'
            f'- Bagian F1: {alpha_:g} × {f1_:.4f} = **{bagian_f1:.4f}**\n'
            f'- Bagian bonus: {1 - alpha_:.2f} × (1 − {k_}/{len(fitur)}) = **{bagian_bonus:.4f}**\n'
            f'- Total fitness = **{bagian_f1 + bagian_bonus:.4f}**'
        )
        st.caption('F1 adalah penentu utama. Bonus channel sengaja kecil dan hanya berfungsi sebagai '
                   'pemecah seri: kalau dua kandidat F1-nya hampir sama, yang channel-nya lebih sedikit menang.')

    st.subheader('Chromosome terbaik dan hasil seleksi')
    st.dataframe(pd.DataFrame([r['mask']], columns=fitur, index=['gene (1 = dipakai)']))
    st.success(f"Channel terpilih ({r['jumlah_channel']} dari {len(fitur)}): "
               + ', '.join(r['channel_terpilih']))
    m1, m2, m3 = st.columns(3)
    m1.metric('Fitness terbaik', f"{r['fitness']:.4f}")
    m2.metric('F1 validation (hasil GA)', f"{r['f1_val']:.4f}")
    m3.metric('F1 validation (semua 14 channel)', f"{r['f1_val_semua_channel']:.4f}")

    st.subheader('Convergence curve')
    fig, ax = plt.subplots(figsize=(9, 4))
    for s, g in h.groupby('seed'):
        ax.plot(g['gen'], g['best_fit'], marker='o', label=f'best (seed {s})')
        ax.plot(g['gen'], g['mean_fit'], ls='--', alpha=0.6, label=f'mean (seed {s})')
    ax.axhline(r['fitness_semua_channel'], color='gray', ls=':', label='semua 14 channel')
    ax.set_xlabel('generasi')
    ax.set_ylabel('fitness')
    ax.legend(fontsize=7, ncol=2)
    tampil(fig)

    st.subheader('Hasil antar run independen')
    st.dataframe(pd.DataFrame(r['per_run']), hide_index=True)
    st.dataframe(pd.DataFrame(r['statistik_antar_run']).T.astype(float).round(4))
    per_run = pd.DataFrame(r['per_run'])
    cnt = Counter(c for s in per_run['channel'] for c in str(s).split(', ') if c)
    frek = pd.Series({c: cnt.get(c, 0) / len(per_run) for c in fitur}, name='frekuensi_terpilih')
    st.markdown('**Seberapa sering tiap channel terpilih** di mask terbaik tiap run:')
    st.bar_chart(frek)
    with st.expander('Riwayat per generasi'):
        st.dataframe(h.round(4), hide_index=True)


# ---------------------------------------------------------------- 4. PSO
def pso():
    r = muat_json(f'pso_result_{MODE}.json')
    h = muat_csv(f'pso_history_{MODE}.csv').copy()
    sw = r['swarm_config']
    n_per = int(sw['n_runs']) * int(sw['n_iter'])
    if 'eksperimen' not in h.columns:
        if len(h) != 2 * n_per:
            st.error('Riwayat PSO tidak sesuai dengan konfigurasi swarm.')
            return
        h['eksperimen'] = ['C'] * n_per + ['D'] * n_per

    st.header('Particle Swarm Optimization: hyperparameter LSTM')
    st.markdown('Setiap **particle** adalah satu set hyperparameter (seq_len, units, dropout, log10 learning rate). '
                'Particle bergerak di **search space** dengan memadukan arah geraknya, memorinya sendiri (**pbest**), '
                'dan posisi terbaik seluruh swarm (**gbest**). Fitness = 1 - F1 validation (diminimalkan).')
    kode = st.radio('Eksperimen', ['C', 'D'], horizontal=True, key='pso_exp',
                    format_func=lambda k: {'C': 'C: PSO + LSTM (14 channel)',
                                           'D': 'D: GA + PSO + LSTM (channel hasil GA)'}[k])
    e = r[kode]

    k1, k2, k3 = st.columns(3)
    k1.subheader('Search space')
    k1.dataframe(pd.DataFrame(r['ruang_pencarian']).T.astype(str))
    k2.subheader('Swarm configuration')
    k2.dataframe(tabel_dict(sw))
    k3.subheader('Evaluasi tiap kandidat')
    k3.dataframe(tabel_dict(r['eval_config']))

    st.subheader('Global best (hyperparameter terbaik)')
    a, b = st.columns([2, 3])
    a.dataframe(tabel_dict(e['hyperparameter']))
    b.metric('F1 validation (hyperparameter PSO)', f"{e['f1_val']:.4f}")
    b.metric('F1 validation (hyperparameter default)', f"{e['f1_val_default']:.4f}")

    st.subheader('Convergence curve')
    hh = h[h['eksperimen'] == kode]
    fig, ax = plt.subplots(figsize=(9, 4))
    for s, g in hh.groupby('seed'):
        ax.plot(g['iter'], 1 - g['gbest_f'], marker='o', label=f'gbest (seed {s})')
        ax.plot(g['iter'], 1 - g['mean_f'], ls='--', alpha=0.5, label=f'rata-rata swarm (seed {s})')
    ax.axhline(e['f1_val_default'], color='gray', ls=':', label='hyperparameter default')
    ax.set_xlabel('iterasi')
    ax.set_ylabel('F1 validation')
    ax.legend(fontsize=7, ncol=2)
    tampil(fig)

    st.subheader('Hasil antar run independen')
    st.dataframe(pd.DataFrame(e['per_run']), hide_index=True)
    st.dataframe(tabel_dict(e['statistik_f1_antar_run'], 'F1 validation'))
    with st.expander('Uji kestabilan (3 seed baru) dan riwayat iterasi'):
        st.dataframe(pd.DataFrame(r['uji_kestabilan']).astype(str), hide_index=True)
        st.dataframe(hh.round(4), hide_index=True)


# ---------------------------------------------------------------- 5. Neural Network
def nn():
    cfg = muat_json('config_model_final.json')
    res6 = muat_json(f'bab6_result_{MODE}.json')
    res7 = muat_json(f'bab7_result_{MODE}.json')
    hist = muat_csv(f'bab6_history_{MODE}.csv')
    mesin = muat_mesin()
    hp = cfg['hyperparameter']
    k = len(mesin.idx)
    par = mesin.jumlah_parameter()
    seed = int(res6['eksperimen']['D']['seed_terbaik'])

    st.header('Neural Network: LSTM')
    st.markdown('Model final adalah **eksperimen D** (channel hasil GA + hyperparameter hasil PSO). '
                'Seed terbaik dipilih dari F1 **validation**, bukan test. '
                'Channel dipakai: ' + ', '.join(mesin.channel) + '.')

    arsitektur = pd.DataFrame([
        dict(layer='Input', keluaran=f'({mesin.seq_len}, {k})', parameter=0,
             keterangan='window: langkah waktu x channel terpilih'),
        dict(layer=f'LSTM ({mesin.units} unit)', keluaran=f'({mesin.units})', parameter=par['lstm'],
             keterangan='membaca urutan dan menyimpan ingatan antar langkah'),
        dict(layer=f"Dropout ({hp['dropout']})", keluaran=f'({mesin.units})', parameter=0,
             keterangan='aktif hanya saat training'),
        dict(layer='Dense (1, sigmoid)', keluaran='(1)', parameter=par['dense'],
             keterangan='probabilitas mata tertutup (0 sampai 1)'),
    ])
    st.subheader('Arsitektur')
    st.dataframe(arsitektur, hide_index=True)
    st.caption(f"Total parameter: {par['total']:,}. Keputusan kelas: probabilitas >= {mesin.threshold} berarti tertutup.")

    tc = res6['train_config']
    hp_tab = dict(seq_len=hp['seq_len'], units=hp['units'], dropout=hp['dropout'],
                  learning_rate=f"{hp['lr']:.2e}", batch_size=tc['batch'], epoch_maks=tc['epochs'],
                  early_stopping_patience=tc['patience'], optimizer='Adam', loss='binary cross-entropy')
    st.subheader('Hyperparameter dan pengaturan training')
    st.dataframe(tabel_dict(hp_tab))

    st.subheader('Kurva training dan validation')
    v = [x for x in res6['eksperimen']['D']['per_seed'] if int(x['seed']) == seed][0]
    hs = hist[(hist['eksperimen'] == 'D') & (hist['seed'] == seed)]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(hs['epoch'], hs['loss'], label='train loss')
    ax.plot(hs['epoch'], hs['val_loss'], label='validation loss')
    ax.axvline(v['epoch_terbaik'], color='gray', ls='--', label=f"epoch terbaik ({v['epoch_terbaik']})")
    ax.set_xlabel('epoch')
    ax.set_ylabel('loss')
    ax.legend()
    tampil(fig)

    st.subheader('Metrik')
    t = [x for x in res7['metrik_per_seed'] if x['eksperimen'] == 'D' and int(x['seed']) == seed][0]
    kolom = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    st.dataframe(pd.DataFrame({'validation': {c: v[c] for c in kolom},
                               'test': {c: t[c] for c in kolom}}).T.round(4))
    fig, ax = plt.subplots(figsize=(4, 3.4))
    gambar_confusion(ax, t['tn'], t['fp'], t['fn'], t['tp'], f"Confusion matrix (test), F1 {t['f1']:.3f}")
    tampil(fig)
    st.caption('LSTM di dashboard dijalankan dengan NumPy dari bobot model Keras final; '
               'kesetaraannya diuji (selisih probabilitas di bawah 0,0001).')


# ---------------------------------------------------------------- 6. Fuzzy
def gambar_mf():
    x = np.linspace(0, 1, 501)
    wi = {'Rendah': '#4C78A8', 'Sedang': '#F58518', 'Tinggi': '#E45756'}
    wo = dict(zip(fz.LABEL_OUTPUT, WARNA_STATUS))
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for ax, judul in zip(axes[:2], ['prob_tertutup (dari LSTM)', 'perclos (proporsi tertutup, 2 detik)']):
        for l in fz.LABEL_INPUT:
            ax.plot(x, fz.mf(fz.MF_INPUT[l], x), color=wi[l], label=l, lw=2)
        ax.set_title(judul, fontsize=9)
        ax.set_xlabel('nilai masukan')
        ax.set_ylabel('derajat keanggotaan')
        ax.legend(fontsize=7)
    for l in fz.LABEL_OUTPUT:
        axes[2].plot(fz.Z, fz.mf(fz.MF_OUTPUT[l], fz.Z), color=wo[l], label=l, lw=2)
    axes[2].set_title('skor_kantuk (keluaran)', fontsize=9)
    axes[2].set_xlabel('skor 0-100')
    axes[2].legend(fontsize=7)
    plt.tight_layout()
    tampil(fig)


@st.cache_data
def permukaan():
    g = np.linspace(0, 1, 41)
    P, Q = np.meshgrid(g, g)
    S = fz.infer(P.ravel(), Q.ravel())['skor'].reshape(P.shape)
    return P, Q, S


def simulator_fuzzy(prefix):
    c1, c2 = st.columns(2)
    p = c1.slider('prob_tertutup (dari LSTM)', 0.0, 1.0, 0.8, 0.01, key=f'{prefix}_p')
    q = c2.slider('perclos (proporsi tertutup dalam 2 detik terakhir)', 0.0, 1.0, 0.5, 0.01, key=f'{prefix}_q')
    r = fz.infer(p, q)

    a, b, c = st.columns(3)
    a.metric('Status', str(r['label'][0]))
    b.metric('Skor kantuk (0-100)', f"{r['skor'][0]:.1f}")
    c.metric('Keyakinan fuzzy', f"{r['keyakinan'][0]:.2f}")

    derajat = pd.DataFrame({'prob_tertutup': {l: float(v[0]) for l, v in r['derajat_prob'].items()},
                            'perclos': {l: float(v[0]) for l, v in r['derajat_perclos'].items()}})
    menyala = [dict(aturan=f'R{i + 1}', jika=f'prob {lp} DAN perclos {lq}', maka=lo,
                    kekuatan=round(float(r['kekuatan_aturan'][0, i]), 3))
               for i, (lp, lq, lo) in enumerate(fz.ATURAN) if r['kekuatan_aturan'][0, i] > 0]
    k1, k2 = st.columns(2)
    k1.markdown('**Fuzzifikasi** (derajat keanggotaan):')
    k1.dataframe(derajat.round(3))
    k2.markdown('**Aturan yang menyala:**')
    k2.dataframe(pd.DataFrame(menyala), hide_index=True)

    fig, ax = plt.subplots(figsize=(8, 3.2))
    for l, w in zip(fz.LABEL_OUTPUT, WARNA_STATUS):
        ax.plot(fz.Z, fz.mf(fz.MF_OUTPUT[l], fz.Z), ls=':', color=w, label=l)
    ax.fill_between(fz.Z, 0, fz.agregat(r['alpha'][0]), color='#E45756', alpha=0.3, label='agregasi')
    ax.axvline(r['skor'][0], color='k', ls='--', label=f"centroid {r['skor'][0]:.1f}")
    ax.set_xlabel('skor kantuk')
    ax.set_ylabel('derajat keanggotaan')
    ax.legend(fontsize=7)
    tampil(fig)


def fuzzy():
    st.header('Fuzzy Inference System')
    st.markdown('Lapisan keputusan **Mamdani** di atas keluaran LSTM. **Fuzzy tidak mengubah prediksi LSTM** '
                'dan tidak ikut GA maupun PSO. Parameter ditetapkan perancang, bukan dipelajari dari data. ')
    st.warning(PERINGATAN + ' "Drowsiness Indication" hanyalah indikator dari mata tertutup yang berkepanjangan.')

    st.subheader('Variabel linguistik dan fungsi keanggotaan')
    baris = []
    for var in ['prob_tertutup', 'perclos']:
        for l in fz.LABEL_INPUT:
            d = fz.MF_INPUT[l]
            baris.append(dict(variabel=var, himpunan=l, bentuk=d[0], parameter=str(list(d[1:]))))
    for l in fz.LABEL_OUTPUT:
        d = fz.MF_OUTPUT[l]
        baris.append(dict(variabel='skor_kantuk (0-100)', himpunan=l, bentuk=d[0], parameter=str(list(d[1:]))))
    st.dataframe(pd.DataFrame(baris), hide_index=True)
    gambar_mf()

    st.subheader('Rule base (9 aturan)')
    matriks = pd.DataFrame(index=list(fz.LABEL_INPUT), columns=list(fz.LABEL_INPUT), dtype=object)
    for lp, lq, lo in fz.ATURAN:
        matriks.loc[lp, lq] = lo
    matriks.index.name = 'prob_tertutup \\ perclos'
    st.dataframe(matriks)
    with st.expander('Daftar aturan IF-THEN'):
        for i, (lp, lq, lo) in enumerate(fz.ATURAN, 1):
            st.text(f'R{i}: JIKA prob_tertutup {lp} DAN perclos {lq} MAKA status {lo}')
    st.caption('Inferensi: AND = min, agregasi = max, defuzzifikasi = centroid. '
               'Keputusan = status berderajat tertinggi pada skor (seri: status yang lebih berat).')

    st.subheader('Permukaan kontrol')
    P, Q, S = permukaan()
    fig, ax = plt.subplots(figsize=(6.5, 5))
    cs = ax.contourf(P, Q, S, levels=np.linspace(15, 85, 15), cmap='RdYlGn_r')
    ax.contour(P, Q, S, levels=[37.5, 62.5], colors='k', linewidths=1.2)
    plt.colorbar(cs, ax=ax, label='skor kantuk')
    ax.set_xlabel('prob_tertutup')
    ax.set_ylabel('perclos')
    ax.set_title('Garis hitam = batas keputusan (37,5 dan 62,5)', fontsize=9)
    tampil(fig)

    st.subheader('Simulator: masukan manual -> keputusan fuzzy')
    simulator_fuzzy('fz')

    fr = muat_json(f'fuzzy_result_{MODE}.json')
    st.subheader('Hasil pada rekaman test (deskriptif)')
    st.markdown('Status fuzzy dibanding label mata asli (jumlah baris, tanpa baris pemanasan):')
    st.dataframe(pd.DataFrame(fr['crosstab_status_vs_label']), hide_index=True)
    st.caption(fr['catatan'])


# ---------------------------------------------------------------- 7. Prediksi / simulasi
def gambar_hasil(out, thr, label=None):
    t = out['waktu_detik'].to_numpy()
    idx = out['status'].map({l: i for i, l in enumerate(fz.LABEL_OUTPUT)})
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    if label is not None:
        axes[0].fill_between(t, 0, 1, where=(np.asarray(label) == 1), color='gray', alpha=0.2,
                             step='mid', label='label asli: tertutup')
    axes[0].plot(t, out['prob_tertutup'], lw=1.1, label='prob_tertutup (LSTM)')
    axes[0].axhline(thr, color='k', ls='--', lw=0.8)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel('probabilitas')
    axes[0].legend(fontsize=7, loc='upper right')
    axes[1].plot(t, out['perclos'], color='#F58518', lw=1.4)
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel('perclos')
    for k, w in enumerate(WARNA_STATUS):
        axes[2].fill_between(t, 0, 100, where=(idx == k).to_numpy(), color=w, alpha=0.22, step='mid')
    axes[2].plot(t, out['skor_kantuk'], color='k', lw=1.2)
    for bts in (37.5, 62.5):
        axes[2].axhline(bts, color='gray', ls=':', lw=0.8)
    axes[2].set_ylim(0, 100)
    axes[2].set_ylabel('skor kantuk')
    axes[2].set_xlabel('waktu (detik); hijau = Awake, kuning = Transition, merah = Drowsiness')
    plt.tight_layout()
    tampil(fig)


def ringkas_status(out):
    sah = out['status'] != ''
    if not sah.any():
        st.info('Belum ada keputusan: data terlalu pendek untuk membentuk window.')
        return
    porsi = (out.loc[sah, 'status'].value_counts(normalize=True)
             .reindex(list(fz.LABEL_OUTPUT)).fillna(0).mul(100).round(1))
    ak = out[sah].iloc[-1]
    a, b, c, d = st.columns(4)
    a.metric('Status terakhir', str(ak['status']))
    b.metric('Skor kantuk terakhir', f"{ak['skor_kantuk']:.1f}")
    c.metric('Probabilitas tertutup terakhir', f"{ak['prob_tertutup']:.3f}")
    d.metric('Keyakinan fuzzy', f"{ak['keyakinan_fuzzy']:.2f}")
    st.dataframe(porsi.to_frame('% waktu'))


def proses_dan_tampilkan(df, mesin, fs, kunci, target, offset=0.0):
    X, err = validasi_csv(df, mesin.fitur)
    if err:
        st.error(err)
        return
    if len(X) <= mesin.seq_len:
        st.error(f'Data terlalu pendek: dibutuhkan lebih dari {mesin.seq_len} baris.')
        return
    out = jalankan_pipeline(mesin, X, fs=fs)
    out['waktu_detik'] = out['waktu_detik'] + offset
    label = df[target].to_numpy() if target in df.columns else None
    ringkas_status(out)
    gambar_hasil(out, mesin.threshold, label)
    if label is not None:
        sah = out['prob_tertutup'].notna().to_numpy()
        m = metrik_biner(label[sah], out.loc[sah, 'kelas_LSTM'].to_numpy())
        st.markdown('**Metrik LSTM pada segmen ini** (dibanding label asli). Segmen pendek, '
                    'jangan dibaca sebagai performa umum model.')
        st.dataframe(pd.DataFrame([{k: round(v, 4) for k, v in m.items()}]), hide_index=True)
    with st.expander('Tabel hasil lengkap'):
        st.dataframe(out.round(4))
    st.download_button('Unduh hasil (CSV)', out.round(4).to_csv(index=False).encode('utf-8'),
                       'hasil_prediksi.csv', 'text/csv', key=f'dl_{kunci}')


def prediksi():
    mesin = muat_mesin()
    target = muat_json('config_prep.json')['target']

    st.header('Prediction / Simulation')
    st.markdown('Alur: **data EEG mentah -> normalisasi -> window -> LSTM -> PERCLOS -> Fuzzy -> status**.')
    st.warning(PERINGATAN)
    t1, t2, t3 = st.tabs(['Contoh data test', 'Unggah CSV', 'Input manual (Fuzzy)'])

    with t1:
        df = muat_csv('contoh_test.csv', 'data')
        total = len(df) / FS
        d_maks = float(min(total, 20.0))
        durasi = st.slider('Durasi segmen (detik)', 3.0, d_maks, float(min(10.0, d_maks)), 0.5, key='pr_durasi')
        m_maks = float(total - durasi)
        mulai = st.slider('Mulai dari detik ke-', 0.0, m_maks, 0.0, 0.5) if m_maks > 0 else 0.0
        a, b = int(mulai * FS), int((mulai + durasi) * FS)
        proses_dan_tampilkan(df.iloc[a:b].reset_index(drop=True), mesin, FS, 'contoh', target, offset=mulai)

    with t2:
        st.markdown(f'CSV harus berisi **{len(mesin.fitur)} kolom channel** dengan nama persis: '
                    f'`{", ".join(mesin.fitur)}`, berisi **nilai mentah** (bukan hasil normalisasi), '
                    'urut menurut waktu. Kolom label `' + target + '` (0/1) boleh ada, dan akan dipakai '
                    'aslinya sebagai pembanding. Model memakai channel hasil GA: ' + ', '.join(mesin.channel) + '.')
        fs = int(st.number_input('Frekuensi sampling (Hz)', 1, 1000, FS, key='pr_fs'))
        st.download_button('Unduh contoh CSV (data test)', (DATA / 'contoh_test.csv').read_bytes(),
                           'contoh_test.csv', 'text/csv', key='dl_sampel_csv')
        berkas = st.file_uploader('Unggah CSV', type=['csv'], key='pr_file')
        if berkas is not None:
            try:
                df_up = pd.read_csv(berkas)
            except Exception as ex:
                st.error(f'CSV tidak bisa dibaca: {ex}')
            else:
                st.caption(f'{len(df_up):,} baris terbaca.')
                proses_dan_tampilkan(df_up, mesin, fs, 'unggah', target)

    with t3:
        st.markdown('Masukkan langsung probabilitas dari LSTM dan PERCLOS untuk melihat keputusan fuzzy.')
        simulator_fuzzy('pr')


# ---------------------------------------------------------------- 8. Perbandingan model
def perbandingan():
    res6 = muat_json(f'bab6_result_{MODE}.json')
    res7 = muat_json(f'bab7_result_{MODE}.json')
    perb = pd.DataFrame(res7['perbandingan'])
    boot = pd.DataFrame(res7['bootstrap']['hasil'])
    acuan = res7['test']['f1_acuan_selalu_tertutup']

    st.header('Model Comparison')
    st.markdown('Lima eksperimen: **A** baseline, **B** GA + LSTM, **C** PSO + LSTM, **D** GA + PSO + LSTM, '
                '**E** D + Fuzzy. Semua dilatih dengan aturan yang sama dan dinilai pada **test set yang '
                'dibuka satu kali**. Fuzzy tidak mengubah prediksi LSTM, jadi metrik klasifikasi E sama dengan D.')

    kolom = ['eksperimen', 'model', 'channel', 'f1_val_mean', 'f1_test_mean', 'f1_test_std', 'auc_test_mean',
             'accuracy_test_mean', 'precision_test_mean', 'recall_test_mean', 'specificity_test_mean']
    st.dataframe(perb[kolom].round(4), hide_index=True)
    st.caption(f'Pembanding kasar: model yang selalu menebak "tertutup" mendapat F1 = {acuan:.3f}.')

    ab = perb[perb['eksperimen'].isin(list('ABCD'))].set_index('eksperimen')
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(ab))
    ax.bar(x - 0.19, ab['f1_val_mean'], 0.38, label='validation (mean)', color='#9AA5B1')
    ax.bar(x + 0.19, ab['f1_test_mean'], 0.38, yerr=ab['f1_test_std'].fillna(0), capsize=4,
           label='test (mean ± std antar seed)', color='#4C78A8')
    ax.axhline(acuan, color='gray', ls=':', label='selalu tebak tertutup')
    ax.set_xticks(x)
    ax.set_xticklabels(list(ab.index))
    ax.set_ylabel('F1')
    ax.legend(fontsize=7)
    tampil(fig)

    st.subheader('Ketidakpastian (block bootstrap 95%)')
    st.dataframe(boot.round(4).astype(str), hide_index=True)
    terbaik = ab['f1_test_mean'].idxmax()
    st.info(f"F1 test rata-rata tertinggi: eksperimen {terbaik} ({ab.loc[terbaik, 'f1_test_mean']:.4f}).")
    for kode in ['B', 'C', 'D']:
        r = boot[boot['eksperimen'] == kode]
        if r.empty:
            continue
        r = r.iloc[0]
        kesimpulan = ('tidak ada bukti perbedaan (selang menyilang nol)' if bool(r['menyilang_nol'])
                      else 'ada bukti perbedaan')
        st.write(f"**{kode} vs A**: selisih F1 {r['selisih_vs_A']:+.4f}, selang 95% "
                 f"[{r['selisih_ci95_bawah']:+.4f}, {r['selisih_ci95_atas']:+.4f}]: {kesimpulan}.")

    st.subheader('Confusion matrix test (seed terpilih lewat validation)')
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, kode in zip(axes, 'ABCD'):
        s = int(res6['eksperimen'][kode]['seed_terbaik'])
        t = [x for x in res7['metrik_per_seed'] if x['eksperimen'] == kode and int(x['seed']) == s][0]
        gambar_confusion(ax, t['tn'], t['fp'], t['fn'], t['tp'], f"{kode}  F1 {t['f1']:.3f}")
    plt.tight_layout()
    tampil(fig)

    st.subheader('Catatan dan keterbatasan')
    st.markdown(
        '- Test set pendek (sekitar 17 detik) dengan sedikit pergantian label, jadi selisih kecil antar eksperimen lemah secara statistik.\n'
        '- Satu rekaman dari satu subjek: hasil belum tentu berlaku untuk orang lain.\n'
        '- Skor validation cenderung optimis karena dipakai GA, PSO, early stopping, dan pemilihan seed.\n'
        '- Proyek ini bukan alat diagnosis medis.')
