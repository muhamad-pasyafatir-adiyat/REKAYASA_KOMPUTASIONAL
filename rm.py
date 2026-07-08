import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

FILE = "Data_Survei_Tingkat_Stres_Mahasiswa.xlsx"
df = pd.read_excel(FILE)

print("=" * 60)
print("INFORMASI DATASET")
print("=" * 60)
print(f"Jumlah data  : {df.shape[0]} baris")
print(f"Jumlah kolom : {df.shape[1]} kolom")
print("\nDistribusi kelas target (Tingkat_Stres):")
print(df["Tingkat_Stres"].value_counts().to_string())


data = df.drop(columns=["No", "ID_Responden"])

kolom_kategorikal = ["Jenis_Kelamin", "Jurusan", "Masalah_Keuangan",
                    "Ikut_Organisasi", "Kerja_Paruh_Waktu"]
for kol in kolom_kategorikal:
    data[kol] = LabelEncoder().fit_transform(data[kol])

X = data.drop(columns=["Tingkat_Stres"])
y = data["Tingkat_Stres"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"\nData latih : {len(X_train)} baris")
print(f"Data uji   : {len(X_test)} baris")

kelas = sorted(y.unique())
cm = confusion_matrix(y_test, y_pred, labels=kelas)

print("\n" + "=" * 60)
print("CONFUSION MATRIX (baris = aktual, kolom = prediksi)")
print("=" * 60)
print(pd.DataFrame(cm,
           index=[f"Aktual {k}" for k in kelas],
                   columns=[f"Pred {k}" for k in kelas]).to_string())

def hitung_metrik(cm, idx):
    TP = cm[idx, idx]
    FP = cm[:, idx].sum() - TP
    FN = cm[idx, :].sum() - TP
    TN = cm.sum() - TP - FP - FN

    accuracy    = (TP + TN) / (TP + TN + FP + FN)
    precision   = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall      = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)

    return TP, FP, FN, TN, accuracy, precision, recall, specificity, f1


print("\n" + "=" * 60)
print("METRIK EVALUASI PER KELAS (One-vs-Rest)")
print("=" * 60)

hasil = []
for i, k in enumerate(kelas):
    TP, FP, FN, TN, acc, prec, rec, spec, f1 = hitung_metrik(cm, i)
    hasil.append([k, TP, FP, FN, TN, acc, prec, rec, spec, f1])
    print(f"\nKelas: {k}")
    print(f"  TP={TP}, FP={FP}, FN={FN}, TN={TN}")
    print(f"  Accuracy    : {acc:.4f}")
    print(f"  Precision   : {prec:.4f}")
    print(f"  Recall      : {rec:.4f}")
    print(f"  Specificity : {spec:.4f}")
    print(f"  F1-score    : {f1:.4f}")

tabel = pd.DataFrame(hasil, columns=["Kelas", "TP", "FP", "FN", "TN",
                                    "Accuracy", "Precision", "Recall",
                                    "Specificity", "F1-score"])

akurasi_total = np.trace(cm) / cm.sum()   # akurasi keseluruhan model

print("\n" + "=" * 60)
print("TABEL RINGKASAN METRIK")
print("=" * 60)
print(tabel.round(4).to_string(index=False))

print("\n" + "=" * 60)
print("HASIL AKHIR (MACRO AVERAGE)")
print("=" * 60)
print(f"Accuracy (keseluruhan) : {akurasi_total:.4f}")
print(f"Precision   (macro)    : {tabel['Precision'].mean():.4f}")
print(f"Recall      (macro)    : {tabel['Recall'].mean():.4f}")
print(f"Specificity (macro)    : {tabel['Specificity'].mean():.4f}")
print(f"F1-score    (macro)    : {tabel['F1-score'].mean():.4f}")
