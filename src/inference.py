
"""Layanan prediksi emosi di atas artefak models/emotion_linear_svc.joblib.

Satu-satunya tempat yang menyentuh artefak. Input = tweet mentah (str),
kerana preprocessing sudah ada di dalam Pipeline.
"""
import json
import time

import joblib
import numpy as np

MAX_CHARS = 1000
MAX_BATCH = 100
LOW_CONFIDENCE = 0.25
# di bawah ini semua skor kelas negatif -> teks di luar domain data latih
# (18/18 kalimat uji out-of-domain punya max score < 0; in-domain hanya 25%)
OUT_OF_DOMAIN_BELOW = 0.0  # dikalibrasi dari confidence OOF S2, lihat model_metadata.json

MODEL_PATH = "models/emotion_linear_svc.joblib"
METADATA_PATH = "models/model_metadata.json"


class InputError(ValueError):
    """Input tidak valid (kosong / terlalu panjang / batch terlalu besar)."""


class EmotionPredictor:
    def __init__(self, model_path=MODEL_PATH, metadata_path=METADATA_PATH):
        self.pipeline = joblib.load(model_path)
        with open(metadata_path, encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.clf = self.pipeline.named_steps["clf"]
        self.vectorizer = self.pipeline.named_steps["tfidf"]
        self.labels = [str(c) for c in self.clf.classes_]
        self.label_id = self.metadata.get("label_mapping_id", {})
        self.feature_names = self.vectorizer.get_feature_names_out()
        self.version = self.metadata.get("version", "unknown")

    # ---------- validasi ----------
    @staticmethod
    def _validate(text):
        if text is None:
            raise InputError("teks tidak boleh null")
        if not isinstance(text, str):
            raise InputError("teks harus string")
        t = text.strip()
        if not t:
            raise InputError("teks tidak boleh kosong")
        if len(t) > MAX_CHARS:
            raise InputError(f"teks melebihi {MAX_CHARS} karakter (dapat {len(t)})")
        return t

    # ---------- inti ----------
    @staticmethod
    def _softmax(scores):
        s = np.asarray(scores, dtype=float)
        e = np.exp(s - s.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)

    def _explain(self, text_clean, kelas, top_k=5):
        """Kontribusi linear tiap kata: tfidf(x) * coef[kelas] (faithful untuk model linear)."""
        X = self.vectorizer.transform([text_clean])
        idx_kelas = self.clf.classes_.tolist().index(kelas)
        coef = self.clf.coef_[idx_kelas]
        kontrib = X.multiply(coef).tocsr()
        nz = kontrib.indices
        if len(nz) == 0:
            return []
        vals = kontrib.data
        urut = np.argsort(vals)
        keluar = []
        for i in urut[::-1][:top_k]:
            if vals[i] > 0:
                keluar.append({"kata": str(self.feature_names[nz[i]]), "bobot": round(float(vals[i]), 4)})
        for i in urut[:top_k]:
            if vals[i] < 0:
                keluar.append({"kata": str(self.feature_names[nz[i]]), "bobot": round(float(vals[i]), 4)})
        return keluar

    def predict_one(self, text, top_k_words=5):
        t = self._validate(text)
        t0 = time.perf_counter()
        prep = self.pipeline.named_steps["prep"]
        text_clean = prep.transform([t])[0]
        scores = self.clf.decision_function(self.vectorizer.transform([text_clean]))[0]
        conf = self._softmax(scores)  # scores 1-D -> (6,)
        i = int(np.argmax(scores))
        emosi = self.labels[i]
        urut = np.argsort(scores)[::-1]
        margin = float(scores[urut[0]] - scores[urut[1]]) if len(urut) > 1 else float("inf")
        out_of_domain = bool(float(scores.max()) < OUT_OF_DOMAIN_BELOW)
        return {
            "emotion": emosi,
            "emotion_id": self.label_id.get(emosi, emosi),
            "confidence": round(float(conf[i]), 4),
            "confidence_type": "softmax dari decision score (bukan probabilitas terkalibrasi)",
            "low_confidence": bool(conf[i] < LOW_CONFIDENCE),
            "out_of_domain": out_of_domain,
            "margin_top1_top2": round(margin, 4),
            "decision_scores": {self.labels[j]: round(float(scores[j]), 4) for j in urut},
            "top_features": self._explain(text_clean, emosi, top_k_words),
            "text_clean": text_clean,
            "input_chars": len(t),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "model_version": self.version,
        }

    def predict_batch(self, texts, top_k_words=5):
        if not isinstance(texts, list):
            raise InputError("texts harus berupa list of string")
        if len(texts) == 0:
            raise InputError("texts tidak boleh kosong")
        if len(texts) > MAX_BATCH:
            raise InputError(f"batch melebihi {MAX_BATCH} teks (dapat {len(texts)})")
        hasil = [self.predict_one(t, top_k_words=top_k_words) for t in texts]
        return {"n": len(hasil), "results": hasil, "model_version": self.version}

    def model_info(self):
        m = self.metadata
        return {
            "model_name": m.get("model_name"),
            "version": self.version,
            "trained_at_utc": m.get("trained_at_utc"),
            "labels": self.labels,
            "label_mapping_id": self.label_id,
            "n_features": int(len(self.feature_names)),
            "metrics": m.get("metrics"),
            "baseline_indobert": m.get("baseline_indobert"),
            "known_limitations": m.get("known_limitations"),
            "limits": {"max_chars": MAX_CHARS, "max_batch": MAX_BATCH,
                            "low_confidence_below": LOW_CONFIDENCE, "out_of_domain_below": OUT_OF_DOMAIN_BELOW},
            "disclaimer": ("Prediksi ini berasal dari model klasifikasi teks untuk tujuan analisis akademik. "
                           "Hasil tidak merepresentasikan keadaan psikologis seseorang secara pasti."),
        }
