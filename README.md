# Emotweeonal - Deployment

Demo deployment untuk klasifikasi emosi tweet berbahasa Indonesia.
Deployment menggunakan **TF-IDF + LinearSVC** sebagai model utama.

> Prediksi ini berasal dari model klasifikasi teks untuk tujuan analisis akademik.
> Hasil tidak merepresentasikan keadaan psikologis seseorang secara pasti.

## Komponen

| Komponen | Platform | Kode |
|---|---|---|
| API | Hugging Face Docker Space atau Render | FastAPI + model LinearSVC |
| UI | Hugging Face Streamlit Space atau Streamlit Community Cloud | Streamlit |

Gunakan dua repo terpisah agar repo deployment tetap kecil dan bersih:

- Repo API: berisi `src/`, model artefak, dan Dockerfile.
- Repo UI: berisi `app.py`, `requirements.txt`, dan `comparison.json` opsional.

## Batasan Model

- Macro F1 5-fold: **0,851145 +/- 0,016786**
- Accuracy 5-fold: **0,848182**
- Model dilatih pada **2.200 tweet** berlabel manusia.
- Model bergantung pada kata kunci dataset.
- Menghapus 24 kata kunci pengumpulan data menurunkan Macro F1 menjadi **0,279949**.
- Tweet yang hanya berisi kata kunci kelas lain memiliki akurasi **0,197**.
- Belum divalidasi pada data tweet baru dan dapat lemah pada sarkasme atau negasi kompleks.

## 1. Siapkan Artefak Model

Model utama tidak disimpan di repo proyek karena model mempunyai ukuran lebih besar dan
direkomendasikan dibagikan sebagai artefak deployment.

Berkas yang diperlukan:

```text
models/emotion_linear_svc.joblib
models/model_metadata.json
models/label_mapping.json
```

Pastikan ketiga berkas tersedia lokal sebelum membuat repo API.

## 2. Deploy API ke Hugging Face

### Buat Space

1. Buka Hugging Face dan pilih **New Space**.
2. Berikan nama, lalu pilih **Docker** sebagai SDK.
3. Pilih template **Blank**.
4. Buat Space kosong.

### Siapkan Repo API

Jalankan dari folder proyek utama dengan Git Bash atau PowerShell.

```bash
git clone https://huggingface.co/spaces/<username>/<nama-space-api> hf-api
cd hf-api

cp -r /c/Users/<username>/OneDrive/Desktop/FP-Datmin/src .
cp -r /c/Users/<username>/OneDrive/Desktop/FP-Datmin/deploy/space-api/. .

cp /c/Users/<username>/OneDrive/Desktop/FP-Datmin/models/emotion_linear_svc.joblib models/
cp /c/Users/<username>/OneDrive/Desktop/FP-Datmin/models/model_metadata.json models/
cp /c/Users/<username>/OneDrive/Desktop/FP-Datmin/models/label_mapping.json models/
```

Isi berkas repo API harus memiliki struktur:

```text
.
|-- Dockerfile
|-- README.md
|-- requirements-deploy.txt
|-- src/
|   |-- api.py
|   |-- inference.py
|   |-- model.py
|   `-- preprocess.py
`-- models/
    |-- emotion_linear_svc.joblib
    |-- model_metadata.json
    `-- label_mapping.json
```

Kemudian push:

```bash
git add .
git commit -m "deploy: emotion API v1.0.0"
git push
```

Docker Space harus mendengarkan pada port **7860**.

Setelah deployment berhasil, uji endpoint:

```bash
curl https://<username>-<nama-space-api>.hf.space/health
curl https://<username>-<nama-space-api>.hf.space/model-info
```

Contoh prediksi:

```bash
curl -X POST "https://<username>-<nama-space-api>.hf.space/predict" \
  -H "Content-Type: application/json" \
  -d '{"text":"gue kesel sama dosen","top_k_words":6,"model":"linear_svc"}'
```

### Endpoint API

| Method | Endpoint | Fungsi |
|---|---|---|
| `GET` | `/health` | Cek status API |
| `GET` | `/model-info` | Informasi model dan versi |
| `GET` | `/metrics` | Ringkasan request dan performa |
| `POST` | `/predict` | Prediksi satu tweet |
| `POST` | `/predict/batch` | Prediksi maksimal 100 tweet |

## 3. Deploy UI ke Hugging Face atau Streamlit Cloud

Repo UI tidak perlu menyertakan model.
UI hanya mengirim teks ke API menggunakan HTTP.

### Opsi A: Hugging Face Streamlit Space

1. Buat Space baru dengan SDK **Streamlit**.
2. Upload `app.py`, `requirements.txt`, dan `comparison.json`.
3. Isi variable/secrets berikut di Space Settings:

```text
API_URL=https://<username>-<nama-space-api>.hf.space
```

4. Tunggu build lalu buka URL Space.

Gunakan berkas yang sudah disiapkan:

```text
deploy/streamlit-cloud/app.py
deploy/streamlit-cloud/requirements.txt
deploy/streamlit-cloud/comparison.json
```

Jika UI berubah di proyek utama, perbarui salinan UI di `deploy/streamlit-cloud/app.py`.

### Opsi B: Streamlit Community Cloud

1. Buat repo GitHub publik khusus UI.
2. Masukkan `app.py`, `requirements.txt`, dan `comparison.json`.
3. Di Streamlit Community Cloud, pilih repo dan set main file menjadi `app.py`.
4. Tambahkan secret:

```toml
API_URL = "https://<username>-<nama-space-api>.hf.space"
```

Jangan gunakan repo utama sebagai repo UI karena isi repo utama mencakup environment training,
dataset, dan artefak yang tidak diperlukan.

## 4. Konfigurasi CORS

Jika API dipanggil langsung oleh UI, set origin UI pada Hugging Face Space atau platform hosting
lainnya.

Contoh:

```text
ALLOWED_ORIGINS=https://<nama-ui>.streamlit.app
```

Untuk beberapa domain, pisahkan dengan koma:

```text
ALLOWED_ORIGINS=https://a.example.com,https://b.example.com
```

Jangan menggunakan `*` untuk deployment publik yang menyimpan atau memproses input pengguna.

## 5. Jalankan API dengan Docker Lokal

```bash
docker build -t emotweeonal-api:1.0.0 -f deploy/Dockerfile.hf .
docker run --rm -p 7860:7860 \
  -e ALLOWED_ORIGINS=http://localhost:8501 \
  -e PRED_LOG=/app/logs/requests.jsonl \
  emotweeonal-api:1.0.0
```

Buka:

```text
http://localhost:7860/health
http://localhost:7860/docs
```

## 6. Deploy ke Render atau Railway

Berikut konfigurasi umum untuk Docker:

- Dockerfile: `deploy/Dockerfile.hf`
- Port: **7860**
- Health check: `/health`
- Environment variable: `ALLOWED_ORIGINS`
- Environment variable: `PRED_LOG=/app/logs/requests.jsonl`

Repo host harus berisi:

```text
Dockerfile
requirements-deploy.txt
src/
models/
```

Pada Render, `render.yaml` yang tersedia di repo proyek sudah dapat digunakan sebagai referensi.

## IndoBERT

API mendukung pilihan backend `indobert`, tetapi backend ini tidak aktif tanpa checkpoint.

Untuk mengaktifkannya:

1. Latih atau unduh `indobert_checkpoint.zip`.
2. Ekstrak checkpoint ke `models/indobert/`.
3. Gunakan Dockerfile BERT:

```text
deploy/Dockerfile.hf.bert
```

Contoh permintaan:

```bash
curl -X POST "https://<api>/predict" \
  -H "Content-Type: application/json" \
  -d '{"text":"gue kesel sama dosen","model":"indobert"}'
```

Jika checkpoint tidak tersedia, API mengembalikan HTTP **503** dengan kode
`model_unavailable`.

## Pre-Deployment Checklist

- [ ] `emotion_linear_svc.joblib` tersedia di repo API.
- [ ] `model_metadata.json` dan `label_mapping.json` tersedia.
- [ ] Docker mendengarkan pada port 7860 untuk Hugging Face atau Render.
- [ ] `/health` mengembalikan status sukses.
- [ ] `/predict` berhasil dipanggil.
- [ ] `ALLOWED_ORIGINS` mengarah ke domain UI yang benar.
- [ ] UI memakai secret `API_URL` yang benar.
- [ ] Disclaimer ditampilkan pada UI.
- [ ] Teks tweet mentah tidak dicatat pada log.

## Keamanan dan Privasi

Log produksi hanya menyimpan:

- timestamp;
- hash teks;
- panjang teks;
- emosi;
- confidence;
- latensi;
- status error.

Teks tweet mentah tidak disimpan.
