import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Mengimpor dataset dari file lokal
try:
    dataset = pd.read_csv('iris.data', header=None, sep=',')
    print("Dataset 'iris.data' berhasil dimuat secara lokal.")
except FileNotFoundError:
    print("Error: File 'iris.data' tidak ditemukan di folder yang sama dengan skrip ini.")
    exit()

# 2. Menyusun data X dan y
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values

# 3. Konversi label string ke numerik
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

# 4. Split dataset menjadi Data Latih dan Data Uji
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Membangun Arsitektur JST dengan 4 layer Dense
model = Sequential([
    Input(shape=(4,)),                          # Input layer untuk 4 fitur Iris
    Dense(1000, activation='relu'),              # Hidden Layer 1 (1000 neuron)
    Dense(500, activation='relu'),               # Hidden Layer 2 (500 neuron)
    Dense(300, activation='relu'),               # Hidden Layer 3 (300 neuron)
    Dense(3, activation='softmax')               # Output Layer (3 kelas spesies)
])

# 6. Menampilkan Ringkasan Model
model.summary()

# 7. Kompilasi Model
model.compile(optimizer='adam', 
              loss='sparse_categorical_crossentropy', 
              metrics=['accuracy'])

# 8. Melatih Model
print("\nMemulai proses pelatihan model...")
history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test))

# 9. Evaluasi Model
print("\nEvaluasi Model pada Data Uji:")
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")

# 10. Visualisasi Grafik Performa
pd.DataFrame(history.history).plot(figsize=(10,6))
plt.title('Grafik Akurasi dan Loss Selama Pelatihan')
plt.xlabel('Epoch')
plt.ylabel('Nilai')
plt.grid(True)
plt.show()

# 11. Confusion Matrix 
predictions = model.predict(X_test)
predicted_classes = predictions.argmax(axis=1)

cm = confusion_matrix(y_test, predicted_classes)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=label_encoder.classes_, 
            yticklabels=label_encoder.classes_)
plt.title('Confusion Matrix - Klasifikasi Spesies Iris')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

# 12. Fungsi Prediksi Data Baru
def predict_new_data():
    print("\n--- Prediksi Data Baru ---")
    try:
        sepal_length = float(input("Masukkan sepal length: "))
        sepal_width = float(input("Masukkan sepal width: "))
        petal_length = float(input("Masukkan petal length: "))
        petal_width = float(input("Masukkan petal width: "))
        
        new_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        prediction = model.predict(new_data)
        predicted_class = prediction.argmax(axis=1)
        predicted_label = label_encoder.inverse_transform(predicted_class)
        print(f"Hasil Prediksi Spesies: {predicted_label[0]}")
    except ValueError:
        print("Input tidak valid. Harap masukkan angka.")

predict_new_data()