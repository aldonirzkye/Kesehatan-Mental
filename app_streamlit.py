import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Klasifikasi Kesehatan Mental",
    page_icon="🧠"
)

model = joblib.load("model_kesehatan_mental1.joblib")

st.title("Klasifikasi Kesehatan Mental")
st.markdown("Aplikasi Machine Learning untuk melihat *kesehatan mental*.")

st.header("Masukkan Data Anda")

Jurusan = st.selectbox("Jurusan", ["Teknik Mesin", "Akuntansi", "Multimedia"])
Usia = st.slider("Usia", 10, 25, 17)
Jenis_Kelamin = st.radio("Jenis Kelamin", ["Laki-laki", "Perempuan"])
Pendapatan_Keluarga = st.selectbox("Pendapatan Keluarga", ["Rendah", "Menengah", "Tinggi"])
Lokasi_Sekolah = st.selectbox("Lokasi Sekolah", ["Rural", "Urban"])
Jumlah_Jam_HP_Harian = st.slider("Jumlah Jam HP Harian", 0, 24, 5)

if st.button("Prediksi", type="primary"):
    data_baru = pd.DataFrame(
        [[Jurusan, Usia, Jenis_Kelamin, Pendapatan_Keluarga, Lokasi_Sekolah, Jumlah_Jam_HP_Harian]],
        columns=["Jurusan", "Usia", "Jenis Kelamin", "Pendapatan Keluarga", "Lokasi Sekolah", "Jumlah Jam HP Harian"]
    )
    prediksi = model.predict(data_baru)[0]
    presentase = max(model.predict_proba(data_baru)[0])
    st.success(f"Model memprediksi *{prediksi}* dengan tingkat keyakinan *{presentase*100:.2f}%*")
    st.balloons()

st.divider()
st.caption("Dibuat dengan ❤ oleh *Aldoni Rizky Eksandi*")