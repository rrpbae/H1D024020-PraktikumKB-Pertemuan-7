# Klasifikasi Spesies Iris dengan Jaringan Saraf Tiruan (JST)

Repositori atau folder ini berisi implementasi Jaringan Saraf Tiruan (Artificial Neural Network) menggunakan pustaka **TensorFlow** untuk mengklasifikasikan spesies bunga Iris (Setosa, Versicolor, dan Virginica) berdasarkan dataset klasik Iris.

## Struktur File

- `pertemuan_7.py`: Skrip utama Python yang berisi seluruh alur program (mulai dari pra-pemrosesan data, pembuatan model, pelatihan, evaluasi, hingga visualisasi dan prediksi data baru).
- `iris.data`: Dataset Iris yang berisi 150 baris data fitur (*sepal length*, *sepal width*, *petal length*, *petal width*) beserta label spesiesnya.

## Fitur Program

Program ini memiliki beberapa alur utama yang akan dieksekusi secara berurutan:
1. **Memuat Data**: Membaca dataset langsung dari file lokal `iris.data`.
2. **Pra-pemrosesan**: Mengonversi label spesies dari bentuk teks menjadi angka (numerik) dan membagi data menjadi data latih (80%) dan data uji (20%).
3. **Membangun Model**: Membuat arsitektur JST *feed-forward* dengan 3 *hidden layer* (menggunakan fungsi aktivasi ReLU) dan 1 *output layer* (menggunakan fungsi Softmax).
4. **Pelatihan & Evaluasi**: Melatih model dengan data latih selama 50 epoch dan mengevaluasi akurasinya menggunakan data uji.
5. **Visualisasi**: 
   - Menampilkan grafik pergerakan metrik *Accuracy* dan *Loss* selama proses pelatihan.
   - Menampilkan *Confusion Matrix* dalam bentuk *heatmap* (visualisasi matriks) untuk melihat detail hasil klasifikasi (mana prediksi yang benar dan yang meleset).
6. **Prediksi Interaktif**: Di akhir program, akan muncul sesi interaktif di terminal di mana pengguna dapat memasukkan nilai-nilai ukuran bunga baru untuk ditebak spesiesnya oleh model yang sudah dilatih.

## Persyaratan dan Instalasi Library

Sebelum menjalankan program ini, pastikan Python sudah terinstal di perangkat Anda. Program ini membutuhkan beberapa library eksternal. Anda bisa menginstalnya dengan membuka terminal atau *command prompt*, lalu menjalankan perintah berikut:

```bash
pip install tensorflow pandas numpy scikit-learn matplotlib seaborn
```

## Cara Menjalankan Program

1. Buka terminal atau *command prompt* (atau terminal bawaan di VS Code).
2. Pastikan Anda berada di dalam folder `pert 7` (folder yang sama dengan file skrip dan datanya).
3. Jalankan skrip Python dengan perintah:

```bash
python pertemuan_7.py
```
atau menggunakan  
```bash
py -3.12 .\pertemuan_7.py
```
4. **Proses Pelatihan**: Program akan mulai melatih model. Anda akan melihat proses berjalannya *epoch* 1 sampai 50 di terminal beserta nilai *loss* dan *accuracy*-nya.
5. **Jendela Visualisasi**: 
   - Setelah pelatihan selesai, sebuah jendela grafik *Akurasi dan Loss* akan terbuka. **Tutup jendela grafik tersebut** agar program bisa melanjutkan ke tahap berikutnya.
   - Selanjutnya, jendela grafik *Confusion Matrix* akan terbuka. **Tutup juga jendela ini** untuk melanjutkan.
6. **Mencoba Prediksi**: Setelah semua grafik ditutup, periksa kembali terminal Anda. Program akan meminta Anda untuk menginputkan 4 ukuran bunga (dalam bentuk angka desimal/float, contoh: `5.1` atau `3`). Masukkan nilainya satu per satu lalu tekan Enter untuk melihat hasil prediksinya!