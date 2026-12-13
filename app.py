"""UI demo Emotweeonal. Jalankan: streamlit run app/streamlit_app.py"""
import os

import pandas as pd
import requests
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
DISCLAIMER = ("Prediksi ini berasal dari model klasifikasi teks untuk tujuan analisis akademik. "
              "Hasil tidak merepresentasikan keadaan psikologis seseorang secara pasti.")
CONTOH = ["aku senang banget hari ini", "gue kesel sama dosen", "takut banget lihat itu",
          "ih jijik melihatnya", "sedih ditinggal pergi", "wow ga nyangka", "tidak senang sama sekali"]
COMPARISON = {'catatan': 'Semua angka = Macro F1 dari prediksi out-of-fold 2.200 tweet, StratifiedKFold(5, seed 42) di '
            'results/folds.csv. Selisih < std atau CI memuat nol = setara (roadmap §5.7).',
 'models': [{'nama': 'TF-IDF (unigram) + LinearSVC',
             'f1': 0.851145,
             'std': 0.016786,
             'acc': 0.848182,
             'waktu_5fold_s': 0.1,
             'gpu': False,
             'artefak_mb': 0.31,
             'dipakai': True,
             'sumber': 'S4-clean / S5-hh'},
            {'nama': 'IndoBERT (indobert-base-p1)',
             'f1': 0.856842,
             'std': 0.021068,
             'acc': 0.853636,
             'waktu_5fold_s': 398.6,
             'gpu': True,
             'artefak_mb': 440,
             'dipakai': False,
             'sumber': 'S5-indobert'},
            {'nama': 'IndoBERT (S3, run terpisah)',
             'f1': 0.855415,
             'std': 0.014376,
             'acc': 0.852727,
             'waktu_5fold_s': 366.0,
             'gpu': True,
             'artefak_mb': 440,
             'dipakai': False,
             'sumber': 'S3-indobert'},
            {'nama': 'IndoBERTweet',
             'f1': 0.844301,
             'std': 0.01475,
             'acc': 0.841818,
             'waktu_5fold_s': 346.0,
             'gpu': True,
             'artefak_mb': 440,
             'dipakai': False,
             'sumber': 'S3-indobertweet'},
            {'nama': 'BiLSTM + fastText (ala paper)',
             'f1': 0.801679,
             'std': 0.013012,
             'acc': 0.798636,
             'waktu_5fold_s': 92.6,
             'gpu': True,
             'artefak_mb': 180,
             'dipakai': False,
             'sumber': 'S3-bilstm'}],
 'per_kelas': [{'kelas': 'anger', 'support': 465, 'f1_svm': 0.7707, 'f1_bert': 0.7709},
               {'kelas': 'disgust', 'support': 350, 'f1_svm': 0.922, 'f1_bert': 0.9183},
               {'kelas': 'fear', 'support': 387, 'f1_svm': 0.9201, 'f1_bert': 0.9299},
               {'kelas': 'joy', 'support': 418, 'f1_svm': 0.8123, 'f1_bert': 0.822},
               {'kelas': 'sadness', 'support': 298, 'f1_svm': 0.8034, 'f1_bert': 0.8161},
               {'kelas': 'surprise', 'support': 282, 'f1_svm': 0.8793, 'f1_bert': 0.8851}],
 'uji_berpasangan': {'delta': 0.005709,
                     'ci95': [-0.005394, 0.016757],
                     'mcnemar_p': 0.372332,
                     'verdict': 'setara (selisih < std, CI memuat nol)'},
 'batasan': {'mask_keyword_f1': 0.279949,
             'mask_keyword_turun_pct': -67.1,
             'akurasi_keyword_kelas_lain': 0.197}}



from src.inference import EmotionPredictor, InputError


class _Lokal:
    """Shim supaya alur render di bawah tidak perlu diubah: meniru objek response."""
    def __init__(self, d, status_code=200):
        self._d = d
        self.status_code = status_code

    def json(self):
        return self._d


@st.cache_resource(show_spinner="Memuat model...")
def _muat_model():
    """Model dimuat in-process - tidak butuh API terpisah (batas free tier hosting)."""
    return EmotionPredictor()


PREDIKTOR, INFO_MODEL, GAGAL_MUAT = None, None, None
try:
    PREDIKTOR = _muat_model()
    INFO_MODEL = PREDIKTOR.model_info()
except Exception as e:  # pragma: no cover
    GAGAL_MUAT = e

st.set_page_config(page_title="Emotweeonal - Demo Emosi Tweet", page_icon="🙂")
st.title("Demo Klasifikasi Emosi Tweet")
st.caption("TF-IDF + LinearSVC - Macro F1 0,851 (5-fold) - 6 emosi Ekman")

with st.sidebar:
    st.subheader("Model")
    if INFO_MODEL is not None:
        st.success(f"v{INFO_MODEL['version']} - {INFO_MODEL['n_features']:,} fitur")
        st.caption("Dimuat in-process, tanpa API terpisah")
    else:
        st.error(f"Model gagal dimuat: {GAGAL_MUAT}")
    st.markdown("---")
    st.warning("Model bergantung pada kata kunci dataset. Menghapus keyword menjatuhkan Macro F1 "
               "dari 0,851 ke 0,280.")

tab_demo, tab_banding, tab_tentang = st.tabs(["Coba prediksi", "Perbandingan model", "Tentang & batasan"])

# ---------------- TAB 1: demo ----------------
with tab_demo:
    pilih = st.selectbox("Contoh cepat", ["-"] + CONTOH)
    teks = st.text_area("Tulis tweet (Indonesia)", value="" if pilih == "-" else pilih, height=90,
                        max_chars=1000, placeholder="contoh: gue kesel sama dosen")

    model_pilihan = st.radio("Model", ["TF-IDF + LinearSVC", "IndoBERT"], horizontal=True,
                             help="IndoBERT hanya aktif kalau checkpoint tersedia di API")
    kode_model = "linear_svc" if model_pilihan.startswith("TF") else "indobert"

    if st.button("Prediksi emosi", type="primary"):
        if not teks.strip():
            st.error("Teks tidak boleh kosong.")
        else:
            r = None
            try:
                if PREDIKTOR is None:
                    raise RuntimeError(f"Model gagal dimuat: {GAGAL_MUAT}")
                if kode_model == "indobert":
                    r = _Lokal(None, status_code=503)
                else:
                    r = _Lokal(PREDIKTOR.predict_one(teks, top_k_words=6))
            except Exception as e:
                st.error(f"Gagal menghubungi API: {e}")
            if r is not None:
                if r.status_code == 503:
                    st.warning("Backend **IndoBERT** tidak ikut di demo publik ini (checkpoint 500 MB). "
                               "Demo memuat TF-IDF + LinearSVC in-process.")
                elif r.status_code != 200:
                    st.error(r.json().get("error", {}).get("message", f"HTTP {r.status_code}"))
                else:
                    d = r.json()
                    kiri, kanan = st.columns([1, 1])
                    with kiri:
                        st.metric("Emosi", d["emotion_id"].capitalize())
                        st.progress(min(1.0, d["confidence"]), text=f"confidence {d['confidence']:.2f}")
                        st.caption("Skala confidence berbeda antar model (LinearSVC: margin, IndoBERT: softmax logits) "
                                   "- jangan dibandingkan angkanya.")
                        if d["low_confidence"]:
                            st.warning("Confidence rendah - prediksi ini tidak dapat diandalkan.")
                    with kanan:
                        st.caption("Skor tiap kelas (decision score)")
                        st.bar_chart(d["decision_scores"])

                    st.subheader("Kata yang paling memengaruhi")
                    fitur = d["top_features"]
                    if fitur:
                        for f in fitur:
                            arah = "mendorong" if f["bobot"] > 0 else "menahan"
                            st.markdown(f"- `{f['kata']}` - {arah} **{d['emotion_id']}** (bobot {f['bobot']:+.3f})")
                    else:
                        st.info("Tidak ada kata dalam kosakata model yang berpengaruh.")

                    with st.expander("Detail teknis"):
                        st.json({k: d[k] for k in ["text_clean", "margin_top1_top2", "latency_ms",
                                                   "confidence_type", "model_version"]})

# ---------------- TAB 2: perbandingan ----------------
with tab_banding:
    comp = COMPARISON
    if not comp:
        st.warning("Berkas comparison.json tidak ditemukan.")
    else:
        st.subheader("Model klasik vs IndoBERT")
        df = pd.DataFrame([{"Model": m["nama"], "Macro F1": m["f1"], "std": m["std"],
                            "Accuracy": m["acc"], "Latih 5-fold (s)": m["waktu_5fold_s"],
                            "GPU": "ya" if m["gpu"] else "tidak", "Artefak (MB)": m["artefak_mb"],
                            "Status": "DIPAKAI" if m["dipakai"] else "pembanding"} for m in comp["models"]])
        st.dataframe(df, hide_index=True, width="stretch")

        u = comp["uji_berpasangan"]
        st.markdown(f"**Uji berpasangan (2.200 tweet):** delta F1 = {u['delta']:+.6f}, "
                    f"bootstrap 95% CI [{u['ci95'][0]:+.6f}, {u['ci95'][1]:+.6f}], McNemar p = {u['mcnemar_p']:.3f} "
                    f"-> **{u['verdict']}**")
        st.caption(comp["catatan"])

        st.subheader("Per kelas")
        st.dataframe(pd.DataFrame(comp["per_kelas"]).rename(columns={
            "kelas": "Kelas", "support": "Jumlah", "f1_svm": "F1 TF-IDF+SVM", "f1_bert": "F1 IndoBERT"}),
            hide_index=True, width="stretch")
        st.caption("Selisih terbesar hanya 0,0126 (sadness); pada disgust model TF-IDF justru lebih tinggi.")

        b = comp["batasan"]
        st.subheader("Batasan yang terukur")
        st.markdown(f"- Menghapus 24 keyword pengumpulan data dari teks uji: Macro F1 "
                    f"**{0.851145:.4f} -> {b['mask_keyword_f1']:.4f}** ({b['mask_keyword_turun_pct']}%)")
        st.markdown(f"- Tweet yang hanya memuat keyword kelas lain: akurasi **{b['akurasi_keyword_kelas_lain']:.3f}**")

# ---------------- TAB 3: tentang ----------------
with tab_tentang:
    st.subheader("Kenapa TF-IDF + LinearSVC, bukan IndoBERT?")
    st.markdown(
        "1. Macro F1 IndoBERT 0,8568 +/- 0,0211 vs TF-IDF + LinearSVC 0,8511 +/- 0,0168. Selisihnya "
        "0,0057, **di bawah simpangan baku** -> setara (roadmap §5.7).\n"
        "2. Uji berpasangan pada 2.200 prediksi yang sama tidak signifikan (McNemar p = 0,372); "
        "IndoBERT hanya unggul di 2 dari 5 fold.\n"
        "3. Biaya: 0,1 s vs 399 s untuk 5 fold, tanpa GPU, artefak 0,31 MB vs ~440 MB.\n"
        "4. Bisa dijelaskan: bobot tiap kata berasal langsung dari koefisien model linear."
    )
    st.info(DISCLAIMER)
    st.caption("Diketahui lemah pada: negasi kompleks (tidak senang -> senang), sarkasme, "
               "teks di luar domain tweet, dan teks tanpa kata kunci emosi. "
               "Belum divalidasi pada data tweet baru dan pergeseran temporal.")

st.markdown("---")
st.info(DISCLAIMER)
