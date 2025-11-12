import streamlit as st
import pandas as pd
import joblib
from datetime import datetime
import os

# ----------------------------
# 1. Load model yang sudah disimpan
# ----------------------------
model = joblib.load('model_random_forest.pkl')

# ----------------------------
# 2. Tampilan aplikasi
# ----------------------------
st.title("📱 Prediksi Tingkat Kecanduan Gadget")
st.write("Isi form di bawah untuk mengetahui prediksi tingkat kecanduan gadget kamu.")

# ----------------------------
# 3. Form input pengguna
# ----------------------------
with st.form("form_prediksi"):
    nama = st.text_input("Nama Lengkap")
    no_hp = st.text_input("Nomor HP")
    umur = st.number_input("Umur", min_value=10, max_value=60, value=15)
    penggunaan_perjam = st.number_input("Penggunaan per jam (total screen time per hari)", min_value=0.0, value=4.0)
    time_social = st.number_input("Waktu di Media Sosial (jam)", min_value=0.0, value=3.0)
    time_gaming = st.number_input("Waktu di Gaming (jam)", min_value=0.0, value=2.0)
    time_education = st.number_input("Waktu di Aplikasi Edukasi (jam)", min_value=0.0, value=1.0)

    submitted = st.form_submit_button("🔮 Prediksi Sekarang")

# ----------------------------
# 4. Jika tombol ditekan → prediksi & simpan data
# ----------------------------
if submitted:
    # Cek apakah semua kolom wajib diisi
    if not nama or not no_hp:
        st.warning("⚠️ Harap isi nama dan nomor HP terlebih dahulu!")
    else:
        # Buat dataframe input baru
        X_new = pd.DataFrame({
            'Age': [umur],
            'Penggunaan_perjam': [penggunaan_perjam],
            'Time_on_Social_Media': [time_social],
            'Time_on_Gaming': [time_gaming],
            'Time_on_Education': [time_education]
        })

        # Prediksi nilai
        prediction = model.predict(X_new)[0]
        prediction = round(prediction, 2)

        # Tentukan kategori
        if prediction <= 3:
            kategori = "Rendah"
        elif prediction <= 6:
            kategori = "Sedang"
        else:
            kategori = "Tinggi"

        # Tampilkan hasil
        st.success(f"🎯 Tingkat Kecanduan: {prediction} ({kategori})")

        # ----------------------------
        # 5. Simpan data ke CSV lokal
        # ----------------------------
        new_data = pd.DataFrame([{
            'Tanggal': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'Nama': nama,
            'Nomor_HP': no_hp,
            'Umur': umur,
            'Penggunaan_perjam': penggunaan_perjam,
            'Time_on_Social_Media': time_social,
            'Time_on_Gaming': time_gaming,
            'Time_on_Education': time_education,
            'Prediksi': prediction,
            'Kategori': kategori
        }])

        # Jika file belum ada, buat file baru
        file_path = 'data_pengguna.csv'
        if not os.path.exists(file_path):
            new_data.to_csv(file_path, index=False)
        else:
            new_data.to_csv(file_path, mode='a', index=False, header=False)

        st.info("✅ Data kamu disimpan di file lokal: data_pengguna.csv")

# ----------------------------
# 6. Catatan footer
# ----------------------------
st.caption("Dibuat dengan ❤️ menggunakan Streamlit dan Random Forest Regressor")
