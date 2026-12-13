"""Fungsi preprocessing bersama untuk proyek Emotweeonal (S0).

Dipindahkan apa adanya dari `notebook.ipynb` bagian B agar seluruh skenario
(S1-S5) menghasilkan `text_light` dan `text_clean` yang identik.
"""

import html
import re

try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
except ImportError as exc:
    raise ImportError("Sastrawi belum terpasang. Jalankan: pip install Sastrawi") from exc

URL_PATTERN = r"https?://\S+|www\.\S+"
MENTION_PATTERN = r"@\w+"
LAUGH_PATTERN = (
    r"\b(?:w?k?(?:wk)+w?|h?(?:ha){2,}h?|(?:he){2,}h?|(?:hi){2,}h?|a?(?:ha)+ha|x(?:ix)+i?)\b"
)

SLANG_DICT = {
    # kata ganti
    "gue": "aku", "gua": "aku", "gw": "aku", "w": "aku", "ak": "aku", "aing": "aku", "sy": "saya", "ku": "aku",
    "lu": "kamu", "lo": "kamu", "loe": "kamu", "km": "kamu", "kau": "kamu", "u": "kamu", "mu": "kamu", "awak": "kamu",
    # negasi
    "ga": "tidak", "gak": "tidak", "gk": "tidak", "g": "tidak", "nggak": "tidak", "ngga": "tidak", "enggak": "tidak",
    "engga": "tidak", "tdk": "tidak", "tak": "tidak", "x": "tidak", "kagak": "tidak", "gada": "tidak ada",
    "gaada": "tidak ada", "gatau": "tidak tahu", "gapapa": "tidak apa apa", "gpp": "tidak apa apa",
    "gausah": "tidak usah", "gabisa": "tidak bisa", "blm": "belum", "jgn": "jangan",
    # kata umum
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "dr": "dari", "dlm": "dalam", "krn": "karena",
    "karna": "karena", "tp": "tapi", "jg": "juga", "aja": "saja", "je": "saja", "sm": "sama", "ama": "sama",
    "kalo": "kalau", "klo": "kalau", "kl": "kalau", "klu": "kalau", "bila": "kalau",
    "udah": "sudah", "udh": "sudah", "dah": "sudah", "sdh": "sudah", "abis": "habis",
    "bgt": "banget", "bngt": "banget", "sngt": "sangat", "bener": "benar", "betul": "benar",
    "org": "orang", "tau": "tahu", "liat": "lihat", "tengok": "lihat", "nampak": "tampak",
    "sampe": "sampai", "smpai": "sampai", "trus": "terus", "trs": "terus", "tetep": "tetap", "ttp": "tetap",
    "emang": "memang", "emg": "memang", "lg": "lagi", "skrg": "sekarang", "jd": "jadi", "pake": "pakai",
    "kayak": "seperti", "kek": "seperti", "macam": "seperti", "mcm": "seperti",
    "gimana": "bagaimana", "gmn": "bagaimana", "gini": "begini", "gitu": "begitu", "gt": "begitu",
    "temen": "teman", "pengen": "ingin", "pgn": "ingin", "nak": "mau", "mo": "mau", "pas": "saat",
    "dikit": "sedikit", "mulu": "melulu", "doang": "saja", "ni": "ini", "tu": "itu", "nih": "ini", "tuh": "itu",
    "n": "dan", "hny": "hanya", "cuma": "hanya", "cuman": "hanya", "mba": "mbak", "kat": "di", "dlu": "dulu",
    "bikin": "membuat", "ngomong": "bicara", "mikir": "pikir", "ketemu": "bertemu", "nonton": "menonton",
    "belom": "belum", "mgkn": "mungkin", "lbh": "lebih", "sebenernya": "sebenarnya", "amet": "amat",
    "laen": "lain", "cpt": "cepat", "nnt": "nanti", "smua": "semua", "uda": "sudah", "gosah": "tidak usah",
    "tida": "tidak", "nyangka": "menyangka", "gemes": "gemas", "cepet": "cepat",
    "nanya": "bertanya", "ngerasa": "merasa", "ngrasa": "merasa", "pdahal": "padahal", "walopun": "walaupun",
    # kata emosi informal
    "kesel": "kesal", "seneng": "senang", "nangis": "menangis", "serem": "seram",
    "bete": "kesal", "baper": "terbawa perasaan", "mager": "malas gerak",
    # tawa & interjeksi
    "wkwk": "haha", "hehe": "haha", "hihi": "haha",
    # entitas sisa
    "amp": "", "rt": "",
}

KEEP_WORDS = {"tidak", "bukan", "belum", "jangan", "tanpa", "sangat", "banget", "terlalu", "amat"}
EXTRA_STOPWORDS = {
    "aku", "kamu", "dia", "kita", "kami", "mereka", "kalian", "saya", "anda", "si", "sang",
    "yang", "sama", "kalau", "saja", "lagi", "jadi", "mau", "buat", "apa", "kan", "sih", "kok",
    "deh", "dong", "lah", "tah", "pun", "mah", "nya", "ya", "yah", "eh", "ah", "oh", "nah", "wah",
    "iya", "kak", "bang", "mas", "mbak", "pak", "gan", "nder", "ngab", "la", "an", "begitu", "begini",
    "the", "a", "i", "of", "to", "is", "in", "and", "it", "so", "you", "me", "my", "for",
}

STOPWORDS = (set(StopWordRemoverFactory().get_stop_words()) | EXTRA_STOPWORDS) - KEEP_WORDS

stemmer = StemmerFactory().create_stemmer()

STEM_EXCEPTIONS = {
    "menangis": "tangis",
    "tangisan": "tangis",
    "ditangisi": "tangis",
}

_stem_cache = {}


def clean_text(text):
    text = html.unescape(str(text)).lower()
    text = re.sub(URL_PATTERN, " ", text)
    text = re.sub(MENTION_PATTERN, " ", text)
    text = text.replace("#", " ")
    text = re.sub(r"\b([a-z]+)2([a-z]*)\b", r"\1 \1\2", text)  # hati2 -> hati hati, mati2an -> mati matian
    text = re.sub(r"(\w)\1{2,}", r"\1", text)                  # gapapaaaa -> gapapa
    text = re.sub(LAUGH_PATTERN, " haha ", text)               # wkwk / hahaha -> haha
    text = re.sub(r"\d+", " ", text)                           # angka
    text = re.sub(r"[^a-z\s]", " ", text)                      # tanda baca & simbol
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    return text.split()


def normalize_slang(tokens, slang_dict=SLANG_DICT):
    normalized = []
    for token in tokens:
        replacement = slang_dict.get(token, token)
        normalized.extend(replacement.split())  # nilai kosong -> token dibuang
    return normalized


def remove_stopwords(tokens, stopwords=STOPWORDS):
    return [token for token in tokens if token not in stopwords and len(token) > 1]


def stem_tokens(tokens):
    out = []
    for token in tokens:
        stemmed = _stem_cache.get(token)
        if stemmed is None:
            stemmed = STEM_EXCEPTIONS.get(token, stemmer.stem(token))
            _stem_cache[token] = stemmed
        out.append(stemmed)
    return out


def preprocess_text(text, remove_stop=True, stem=True):
    tokens = normalize_slang(tokenize(clean_text(text)))
    if remove_stop:
        tokens = remove_stopwords(tokens)
    if stem:
        tokens = stem_tokens(tokens)
    return " ".join(tokens)
