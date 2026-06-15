# =========================================================
# PREDIKSI DAN KLASIFIKASI KEPADATAN WISATAWAN
# DANAU PAISUPOK
# METODE:
# 1. REGRESI LINEAR
# 2. SUPPORT VECTOR CLASSIFIER (SVC)
# =========================================================

# =========================================================
# IMPORT LIBRARY
# =========================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVC

from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt

# =========================================================
# MEMBACA DATASET
# =========================================================

file_path = "dataset_danau_paisupok_realistis.xlsx"

df = pd.read_excel(file_path)

# =========================================================
# MENAMPILKAN DATA TAHUN 2018 - 2025
# =========================================================

print("\n===== DATASET DANAU PAISUPOK =====\n")

for i, tahun in enumerate(df['Tahun']):
    print(f"{i}. {tahun}")

# =========================================================
# PREPROCESSING DATA
# =========================================================

# Encoding data kategori
le_partisipasi = LabelEncoder()
le_kondisi = LabelEncoder()

df['Partisipasi_Masyarakat'] = le_partisipasi.fit_transform(
    df['Partisipasi_Masyarakat']
)

df['Kondisi_Pengelolaan'] = le_kondisi.fit_transform(
    df['Kondisi_Pengelolaan']
)

# =========================================================
# REGRESI LINEAR
# PREDIKSI JUMLAH WISATAWAN
# =========================================================

print("\n===== REGRESI LINEAR =====")

# Feature dan target
X_regresi = df[[
    'Pendapatan_Desa',
    'Tiket_Masuk',
    'Sewa_Perahu',
    'Sewa_Snorkeling',
    'Sewa_Gazebo',
    'Homestay',
    'Jumlah_Pengelola',
    'Partisipasi_Masyarakat',
    'Kondisi_Pengelolaan'
]]

y_regresi = df['Jumlah_Wisatawan']

# Split data
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_regresi,
    y_regresi,
    test_size=0.2,
    random_state=42
)

# Model regresi
model_regresi = LinearRegression()

# Training
model_regresi.fit(X_train_reg, y_train_reg)

# Prediksi
y_pred_reg = model_regresi.predict(X_test_reg)

# =========================================================
# EVALUASI REGRESI
# =========================================================

mae = mean_absolute_error(y_test_reg, y_pred_reg)

mse = mean_squared_error(y_test_reg, y_pred_reg)

rmse = np.sqrt(mse)

r2 = r2_score(y_test_reg, y_pred_reg)

print("MAE  :", mae)
print("MSE  :", mse)
print("RMSE :", rmse)
print("R2 Score :", r2)

# =========================================================
# HASIL PREDIKSI TAHUNAN
# =========================================================

print("\n===== HASIL PREDIKSI TAHUNAN =====\n")

hasil_prediksi = model_regresi.predict(X_regresi)

for i in range(len(df)):
    print(
        f"{i}. Tahun {df['Tahun'][i]} "
        f"- Aktual: {df['Jumlah_Wisatawan'][i]} "
        f"- Prediksi: {int(hasil_prediksi[i])}"
    )

# =========================================================
# VISUALISASI REGRESI
# =========================================================

plt.figure(figsize=(10,5))

plt.plot(
    df['Tahun'],
    df['Jumlah_Wisatawan'],
    marker='o',
    label='Data Aktual'
)

plt.plot(
    df['Tahun'],
    hasil_prediksi,
    marker='x',
    label='Prediksi Regresi'
)

plt.title('Prediksi Jumlah Wisatawan Danau Paisupok')

plt.xlabel('Tahun')

plt.ylabel('Jumlah Wisatawan')

plt.xticks(df['Tahun'])

plt.legend()

plt.grid(True)

plt.show()

# =========================================================
# MEMBUAT KATEGORI KEPADATAN
# =========================================================

def kategori_kepadatan(x):

    if x < 5000:
        return 'Sepi'

    elif x < 15000:
        return 'Sedang'

    else:
        return 'Padat'

df['Kepadatan'] = df['Jumlah_Wisatawan'].apply(
    kategori_kepadatan
)

# =========================================================
# ENCODING TARGET KLASIFIKASI
# =========================================================

le_kepadatan = LabelEncoder()

df['Kepadatan'] = le_kepadatan.fit_transform(
    df['Kepadatan']
)

# =========================================================
# SUPPORT VECTOR CLASSIFIER (SVC)
# =========================================================

print("\n===== SUPPORT VECTOR CLASSIFIER =====")

# Feature dan target klasifikasi
X_klasifikasi = df[[
    'Pendapatan_Desa',
    'Tiket_Masuk',
    'Sewa_Perahu',
    'Sewa_Snorkeling',
    'Sewa_Gazebo',
    'Homestay',
    'Jumlah_Pengelola'
]]

y_klasifikasi = df['Kepadatan']

# Split data
X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
    X_klasifikasi,
    y_klasifikasi,
    test_size=0.2,
    random_state=42
)

# Model SVC
model_svc = SVC(kernel='rbf')

# Training
model_svc.fit(X_train_cls, y_train_cls)

# Prediksi
y_pred_cls = model_svc.predict(X_test_cls)

# =========================================================
# EVALUASI SVC
# =========================================================

akurasi = accuracy_score(y_test_cls, y_pred_cls)

print("Akurasi SVC :", akurasi)

print("\n===== CLASSIFICATION REPORT =====")

print(classification_report(
    y_test_cls,
    y_pred_cls
))

print("\n===== CONFUSION MATRIX =====")

print(confusion_matrix(
    y_test_cls,
    y_pred_cls
))

# =========================================================
# VISUALISASI SVC
# =========================================================

plt.figure(figsize=(8,5))

plt.plot(
    y_test_cls.values,
    marker='o',
    label='Aktual'
)

plt.plot(
    y_pred_cls,
    marker='x',
    label='Prediksi SVC'
)

plt.title('Klasifikasi Kepadatan Wisatawan')

plt.xlabel('Data Ke-')

plt.ylabel('Kategori Kepadatan')

plt.legend()

plt.grid(True)

plt.show()

# =========================================================
# CONTOH PREDIKSI DATA BARU
# =========================================================

print("\n===== CONTOH PREDIKSI DATA BARU =====")

data_baru = pd.DataFrame({

    'Pendapatan_Desa': [250000000],
    'Tiket_Masuk': [8000],
    'Sewa_Perahu': [1200],
    'Sewa_Snorkeling': [450],
    'Sewa_Gazebo': [350],
    'Homestay': [120],
    'Jumlah_Pengelola': [10],
    'Partisipasi_Masyarakat': [1],
    'Kondisi_Pengelolaan': [2]

})

# Prediksi jumlah wisatawan
prediksi_wisatawan = model_regresi.predict(
    data_baru
)

print("\nPrediksi Jumlah Wisatawan :")

print(round(prediksi_wisatawan[0]))