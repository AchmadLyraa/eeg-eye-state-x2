"""Dashboard Streamlit: Intelligent EEG Eye-State Monitoring (GA - PSO - LSTM - Fuzzy)."""
import streamlit as st

st.set_page_config(page_title='EEG Eye-State Hybrid AI', page_icon='🧠', layout='wide')

from src import halaman  # noqa: E402

HALAMAN = {
    '1. Project Overview': halaman.overview,
    '2. Dataset Explorer': halaman.dataset,
    '3. GA Optimization': halaman.ga,
    '4. PSO Optimization': halaman.pso,
    '5. Neural Network': halaman.nn,
    '6. Fuzzy Inference': halaman.fuzzy,
    '7. Prediction / Simulation': halaman.prediksi,
    '8. Model Comparison': halaman.perbandingan,
}

st.sidebar.title('Navigasi')
pilih = st.sidebar.radio('Halaman', list(HALAMAN), key='nav')
st.sidebar.caption('Kelompok X2 | TE2514031 Kecerdasan Buatan | ITK')
st.sidebar.caption('Bukan alat diagnosis medis.')

HALAMAN[pilih]()
