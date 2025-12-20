#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
This script demonstrates the construction of a TF-IDF vector model and the calculation
of inter-document distances for a small corpus of Dutch texts.
It can AUTOMATICALLY download long Dutch texts from the web,
extract text from HTML/PDF, calculate text length,
trim it within 10k–100k characters, and add it to the corpus.

Steps:
1) Local short examples (climate, sports, politics).
2) Loading additional long NL texts via URL (HTML or PDF).
3) Preprocessing: tokenization, lowercasing, filtering digits/punctuation/stop words;
   optional stemming (nltk SnowballStemmer).
4) scikit-learn TF-IDF matrix.
5) Cosine distances and Jaccard similarity.
6) Saving to CSV and printing summaries (including summary of downloaded text lengths).

Requirements (for network loading/parsing):
    pip install requests beautifulsoup4
Recommended (for PDF):
    pip install pdfminer.six  # or PyPDF2 (as fallback)
Additional (for visualizations):
    pip install matplotlib scipy scikit-learn wordcloud
"""

import io
import re
import json
import time
import os
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, List, Set
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import pairwise_distances

# ---- Helper functions for Pillow-rendered Word Cloud (fallback without C++) ----

def _rects_intersect(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)


def _find_font_path() -> Optional[str]:
    candidates = [
        os.path.join(os.environ.get('WINDIR', 'C:\\Windows'), 'Fonts', 'arial.ttf'),
        os.path.join(os.environ.get('WINDIR', 'C:\\Windows'), 'Fonts', 'segoeui.ttf'),
        os.path.join(os.environ.get('WINDIR', 'C:\\Windows'), 'Fonts', 'seguiemj.ttf'),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def _render_tag_cloud_pillow(freqs: Dict[str, int], out_path: str, title: Optional[str] = None,
                              width: int = 1000, height: int = 700, bg: str = 'white',
                              max_words: int = 300) -> bool:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return False

    if not freqs:
        return False

    items = sorted(freqs.items(), key=lambda kv: kv[1], reverse=True)[:max_words]
    values = [v for _, v in items]
    vmin, vmax = min(values), max(values)
    if vmax == vmin:
        vmax = vmin + 1

    MIN_F, MAX_F = 16, 96
    def scale(v: int) -> int:
        return int(MIN_F + (MAX_F - MIN_F) * (v - vmin) / (vmax - vmin))

    img = Image.new('RGB', (width, height), color=bg)
    draw = ImageDraw.Draw(img)

    top_margin = 10
    if title:
        try:
            font_path_title = _find_font_path()
            title_font = ImageFont.truetype(font_path_title, 28) if font_path_title else ImageFont.load_default()
        except Exception:
            title_font = ImageFont.load_default()
        tb = draw.textbbox((0, 0), title, font=title_font)
        draw.text(((width - (tb[2] - tb[0])) // 2, top_margin), title, fill=(10, 10, 10), font=title_font)
        top_margin = (tb[3] - tb[1]) + 20

    try:
        font_path = _find_font_path()
    except Exception:
        font_path = None

    placed: List[Tuple[int, int, int, int]] = []
    cx, cy = width // 2, (height + top_margin) // 2

    def spiral_points(max_iter: int = 4000):
        a, b = 2.0, 2.0
        theta = 0.0
        for _ in range(max_iter):
            r = a + b * theta
            x = int(cx + r * np.cos(theta))
            y = int(cy + r * np.sin(theta))
            theta += 0.15
            yield x, y

    for word, val in items:
        size = scale(val)
        try:
            font = ImageFont.truetype(font_path, size) if font_path else ImageFont.load_default()
        except Exception:
            font = ImageFont.load_default()

        wbox = draw.textbbox((0, 0), word, font=font)
        bw = int(wbox[2] - wbox[0])
        bh = int(wbox[3] - wbox[1])
        if bw <= 0 or bh <= 0:
            continue

        placed_ok = False
        for (px, py) in spiral_points():
            x = int(px - bw // 2)
            y = int(py - bh // 2)
            if y < top_margin or x < 0 or (x + bw) > width or (y + bh) > height:
                continue
            rect = (x, y, x + bw, y + bh)
            if all(not _rects_intersect(rect, other) for other in placed):
                draw.text((x, y), word, fill=(20, 20, 20), font=font)
                placed.append(rect)
                placed_ok = True
                break
        if not placed_ok:
            continue

    try:
        img.save(out_path, format='PNG')
        return True
    except Exception:
        return False

# ---- Parameters ----
# Enable stemming if nltk is installed and dictionaries are downloaded
USE_STEMMING = True  # Set to True to use stemming
# Manage network downloads
ENABLE_REMOTE_FETCH = True
# Additional visualizations
ENABLE_EXTRAS = True

# ---- Documents (local examples) ----
# Initially empty; fallback added below if remote texts are unavailable.
documents: Dict[str, str] = {}

# ---- Config for loading long texts ----
MIN_CHARS = 10_000
MAX_CHARS = 1_000_000
TRIM_POLICY = "head"  # 'head' | 'tail' | 'middle'
REQUEST_TIMEOUT = 10
REQUEST_RETRIES = 1
REQUEST_SLEEP = 0.5  # seconds between retries

# List of sources: (key, url)
REMOTE_SOURCES: List[Tuple[str, str]] = [
    # Climate
    ("K1", "https://cdn.knmi.nl/system/about_blocks/files/000/000/001/original/KNMI23_klimaatscenarios_gebruikersrapport_23-03.pdf?1760364457="),
    ("K2", "https://www.rijksoverheid.nl/binaries/rijksoverheid/documenten/rapporten/2023/09/19/deltaprogramma-2024/deltaprogramma-2024.pdf"),
    ("K3", "https://www.pbl.nl/system/files/document/2025-09/pbl-2025-klimaat-en-energieverkenning-2025-5692.pdf"),

    # Sport
    ("S1", "https://cdn.nocnsf.nl/media/mrdl2tlc/sportagenda-2032.pdf"),
    ("S2", "https://cdn.nocnsf.nl/media/1l4l0oz3/strategisch-kader-topsport-2032-def.pdf"),
    ("S3", "https://www.knvb.nl/downloads/bestand/29169/reglementen-amateurvoetbal-seizoen-2024-25versie-januари-2025-schoon"),

    # Politics
    ("P1", "https://www.tweedekamer.nl/downloads/document?id=2024D19455"),
    ("P2", "https://www.rijksoverheid.nl/binaries/rijksoverheid/documenten/publicaties/2024/07/02/regeringsverklaring-kabinet-schoof/regeringsverklaring-kabinet-schoof-3-juli-2024-v2.pdf"),
    ("P3", "https://www.tweedekamer.nl/downloads/document?id=2024D33033"),
]

# ---- Network dependencies block ----
try:
    import requests
except ImportError:
    requests = None  # type: ignore

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None  # type: ignore

# ---- Stemming (optional) ----
if USE_STEMMING:
    try:
        from nltk.stem.snowball import SnowballStemmer
        stemmer = SnowballStemmer('dutch')
    except ImportError:
        SnowballStemmer = None  # type: ignore[assignment]
        print("nltk module not found. Stemming disabled.")
        USE_STEMMING = False
        stemmer = None
else:
    stemmer = None

# ---- Dutch stop words ----
stop_words: Set[str] = set()

# Regex for tokenization
token_pattern = re.compile(r"[\w'-]+", re.UNICODE)


def tokenize_text(text: str) -> List[str]:
    """Raw tokenization without filtering."""
    text = text.lower()
    return token_pattern.findall(text)


def normalize_tokens(tokens: List[str]) -> List[str]:
    """Removes tokens with digits and non-alphabetic tokens;
    filters tokens containing characters outside the allowed Dutch alphabet."""
    out: List[str] = []
    allowed = _dutch_alphabet_set()
    for tok in tokens:
        if any(ch.isdigit() for ch in tok):
            continue
        if not tok.isalpha():
            continue
        if any(ch not in allowed for ch in tok):
            continue
        out.append(tok)
    return out


def remove_stopwords(tokens: List[str]) -> List[str]:
    return [t for t in tokens if t not in stop_words]


def apply_stemming(tokens: List[str]) -> List[str]:
    if USE_STEMMING and stemmer is not None:
        return [stemmer.stem(t) for t in tokens]
    return tokens


def preprocess_text(text: str) -> List[str]:
    """Full preprocessing: tokenization -> normalization -> stop word removal -> (opt.) stemming."""
    raw = tokenize_text(text)
    norm = normalize_tokens(raw)
    no_stop = remove_stopwords(norm)
    final = apply_stemming(no_stop)
    return final


# ==========================
#      NETWORK DOWNLOAD
# ==========================

@dataclass
class FetchResult:
    ok: bool
    key: str
    url: str
    text: str
    error: Optional[str] = None
    raw_len: int = 0
    kept_len: int = 0


def _normalize_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _trim_text(s: str, min_chars: int, max_chars: int, policy: str = "head") -> str:
    if len(s) <= max_chars:
        return s
    if policy == "tail":
        return s[-int(max_chars):]
    if policy == "middle":
        start = (len(s) - int(max_chars)) // 2
        return s[start:start + int(max_chars)]
    return s[:int(max_chars)]  # 'head'


def _extract_html_text(content: bytes, url: str) -> str:
    parser = "lxml"
    try:
        if BeautifulSoup is None:
            raise RuntimeError("BeautifulSoup not installed")
        soup = BeautifulSoup(content, parser)
    except Exception:
        if BeautifulSoup is None:
            return ""
        soup = BeautifulSoup(content, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text()
    return _normalize_spaces(text)


def _extract_pdf_text(content: bytes) -> str:
    try:
        from pdfminer.high_level import extract_text as pdf_extract_text
        return _normalize_spaces(pdf_extract_text(io.BytesIO(content)))
    except Exception:
        try:
            import importlib
            PyPDF2 = importlib.import_module('PyPDF2')
            reader = PyPDF2.PdfReader(io.BytesIO(content))
            pages = []
            for p in reader.pages:
                try:
                    pages.append(p.extract_text() or "")
                except Exception:
                    pages.append("")
            return _normalize_spaces(" ".join(pages))
        except Exception as e2:
            raise RuntimeError(
                f"Failed to parse PDF (install pdfminer.six or PyPDF2): {e2}"
            )


def _http_get(url: str, timeout: int, retries: int, sleep_s: float):
    if requests is None:
        raise RuntimeError("Network modules not installed (requests)")
    last_err = None
    for _ in range(retries + 1):
        try:
            resp = requests.get(
                url,
                timeout=timeout,
                headers={"User-Agent": "Mozilla/5.0 (TFIDF-Downloader/1.0)"},
            )
            resp.raise_for_status()
            return resp
        except Exception as e:
            last_err = e
            time.sleep(sleep_s)
    raise last_err  # type: ignore


def fetch_and_extract(key: str, url: str) -> FetchResult:
    try:
        r = _http_get(url, REQUEST_TIMEOUT, REQUEST_RETRIES, REQUEST_SLEEP)
        ctype = r.headers.get("Content-Type", "").lower()
        content = r.content
        if (".pdf" in url.lower()) or ("application/pdf" in ctype):
            text = _extract_pdf_text(content)
        else:
            text = _extract_html_text(content, url)
        raw_len = len(text)
        if raw_len == 0:
            return FetchResult(
                ok=False,
                key=key,
                url=url,
                text="",
                error="Empty text after parsing",
                raw_len=raw_len,
                kept_len=0,
            )
        trimmed = _trim_text(text, MIN_CHARS, MAX_CHARS, TRIM_POLICY)
        kept_len = int(len(trimmed))
        note = None
        if kept_len < MIN_CHARS:
            note = f"Text shorter than {MIN_CHARS} characters"
        return FetchResult(
            ok=True,
            key=key,
            url=url,
            text=trimmed,
            error=note,
            raw_len=raw_len,
            kept_len=kept_len,
        )
    except Exception as e:
        return FetchResult(
            ok=False,
            key=key,
            url=url,
            text="",
            error=f"Download/Parsing error: {e}",
            raw_len=0,
            kept_len=0,
        )


# ==========================
#       OUTPUT UTILS
# ==========================

def _load_stopwords_from_json(json_path: str, lang_code: str) -> List[str]:
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        lst = data.get(lang_code) or []
        return sorted(set(lst))
    except Exception:
        return []


def _print_section(title: str) -> None:
    print(f"\n{title}")


def _unique_alpha_chars(texts: List[str]) -> List[str]:
    chars = set()
    for t in texts:
        for ch in t:
            if ch.isalpha():
                chars.add(ch)
    return sorted(chars, key=lambda c: (c.lower(), c.isupper()))


def _dutch_alphabet_set() -> set:
    listed = [
        'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v','w','x','y','z',
        'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
        'á','à','â','ä','Á','À','Â','Ä',
        'é','è','ê','ë','É','È','Ê','Ë',
        'í','î','ï','Í','Î','Ï',
        'ó','ô','ö','Ó','Ô','Ö',
        'ú','ù','û','ü','Ú','Ù','Û','Ü',
        'ÿ','Ÿ',
    ]
    return set(listed)


# ==========================
#           MAIN
# ==========================

def main() -> None:
    # ---- Download remote NL texts ----
    remote_documents: Dict[str, str] = {}
    download_log: List[FetchResult] = []

    if ENABLE_REMOTE_FETCH:
        print("=== Downloading long Dutch texts ===")
        for key, url in REMOTE_SOURCES:
            res = fetch_and_extract(key, url)
            download_log.append(res)
            if res.ok and res.text:
                remote_documents[key] = res.text
                print(f"[OK ] {key} {url}\n      length: raw={res.raw_len} -> kept={res.kept_len}")
                if res.error:
                    print(f"      Note: {res.error}")
            else:
                print(f"[ERR] {key} {url}\n      {res.error}")

    docs: Dict[str, str] = dict(documents)
    docs.update(remote_documents)

    # Fallback collection if no documents available
    if not docs:
        fallback_docs = {
            'K1': ("Climate", ("Klimaatverandering beïnvloedt temperatuur, neerslag en zeespiegel. "
                               "Beleidsmaatregelen richten zich op mitigatie en adaptatie. ") * 50),
            'K2': ("Climate", ("Energietransitie versnelt door innovatie in wind- en zonne-energie. "
                               "Internationale afspraken stimuleren emissiereductie. ") * 50),
            'K3': ("Climate", ("De stijgende zeespiegel vraagt om dijkversterking en ruimtelijke adaptatie. "
                               "Weerextremen komen vaker voor. ") * 50),

            'S1': ("Sport", ("Sport bevordert gezondheid, teamwork en discipline. "
                              "Lokale verenigingen ondersteunen deelname voor iedereen. ") * 50),
            'S2': ("Sport", ("Topsportprogramma's ontwikkelen talent en infrastructuur. "
                              "Coaching en data-analyse verbeteren prestaties. ") * 50),
            'S3': ("Sport", ("Evenementen brengen fans samen en stimuleren economie. "
                              "Fair play en inclusie staan centraal. ") * 50),

            'P1': ("Politics", ("Politiek omvat besluitvorming, parlementair debat en publieke verantwoording. "
                                 "Regeringsbeleid bepaalt maatschappelijke prioriteiten. ") * 50),
            'P2': ("Politics", ("Wetgeving ontstaat via overleg, commissies en stemmingen. "
                                 "Transparantie en rechtsstaat zijn pijlers van democratie. ") * 50),
        }
        docs = {k: v for k, (_, v) in fallback_docs.items()}

    doc_keys: List[str] = list(docs.keys())
    corpus = list(docs.values())
    n_docs = len(corpus)

    if download_log:
        with open("downloaded_docs_lengths.csv", "w", encoding="utf-8") as f:
            f.write("key,url,raw_len,kept_len,ok,error\n")
            for r in download_log:
                err = (r.error or "").replace(",", " ")
                f.write(f"{r.key},{r.url},{r.raw_len},{r.kept_len},{int(r.ok)},{err}\n")

    doc_labels = [f"doc {i}" for i in range(1, n_docs + 1)]

    # 1) Tokenization
    raw_tokens_per_doc: List[List[str]] = [tokenize_text(text) for text in corpus]
    _print_section("1) Tokenization (converting each document to a list of tokens)")
    for i, toks in enumerate(raw_tokens_per_doc, start=1):
        sample = ", ".join(toks[:10]) + (" ..." if len(toks) > 10 else "")
        print(f"  doc {i}: tokens={len(toks)} | sample: {sample}")

    # 2) Normalization
    normalized_tokens_per_doc: List[List[str]] = [normalize_tokens(toks) for toks in raw_tokens_per_doc]
    _print_section("2) Normalization (removing tokens with digits and characters outside the alphabet)")
    for i, toks in enumerate(normalized_tokens_per_doc, start=1):
        print(f"  doc {i}: tokens after normalization={len(toks)}")

    lexicon_chars = _unique_alpha_chars(corpus)
    nl_alpha = _dutch_alphabet_set()
    unknown = [ch for ch in lexicon_chars if ch not in nl_alpha]
    if unknown:
        print("  Warning: characters outside the Dutch alphabet found: " + ", ".join(sorted(set(unknown))))

    # 3) Stop word removal
    json_sw = _load_stopwords_from_json('stopwords-iso.json', 'nl')
    if json_sw:
        stop_words.update(json_sw)
    _print_section("3) Stop word removal")
    print(f"  Loaded stop words (total): {len(stop_words)}")
    no_stop_tokens_per_doc: List[List[str]] = [remove_stopwords(toks) for toks in normalized_tokens_per_doc]
    for i, toks in enumerate(no_stop_tokens_per_doc, start=1):
        print(f"  doc {i}: tokens after stop word removal={len(toks)}")

    # 4) Stemming
    _print_section("4) Stemming")
    if USE_STEMMING and stemmer is not None:
        stemmed_tokens_per_doc: List[List[str]] = [apply_stemming(toks) for toks in no_stop_tokens_per_doc]
        for i, toks in enumerate(stemmed_tokens_per_doc, start=1):
            print(f"  doc {i}: tokens after stemming={len(toks)}")
        tokens_per_doc: List[List[str]] = stemmed_tokens_per_doc
    else:
        print("  (disabled)")
        tokens_per_doc = no_stop_tokens_per_doc

    # 5) Corpus Lexicon Formation
    term_counters: List[Counter] = [Counter(toks) for toks in tokens_per_doc]
    vocab_terms = sorted(set().union(*[set(cnt.keys()) for cnt in term_counters]))
    _print_section("5) Corpus Lexicon Formation")
    print(f"  Lexicon size: {len(vocab_terms)}")

    def save_frequency_table(counters: List[Counter], terms: List[str], filename: str, binary: bool = False) -> None:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(',' + ','.join(doc_labels) + '\n')
            for term in terms:
                row = []
                for cnt in counters:
                    v = cnt.get(term, 0)
                    if binary:
                        v = 1 if v > 0 else 0
                    row.append(str(v))
                f.write(term + ',' + ','.join(row) + '\n')

    save_frequency_table(term_counters, vocab_terms, 'frequency_table.csv', binary=False)

    # 6) Frequency Dampening (sqrt)
    _print_section("6) Frequency Dampening (sqrt function)")
    with open('frequency_table_sqrt.csv', 'w', encoding='utf-8') as f:
        f.write(',' + ','.join(doc_labels) + '\n')
        for term in vocab_terms:
            row = []
            for cnt in term_counters:
                row.append(f"{np.sqrt(cnt.get(term, 0)):.6f}")
            f.write(term + ',' + ','.join(row) + '\n')
    print("  Saved: frequency_table_sqrt.csv")

    # 7) TF-IDF Transformation
    _print_section("7) TF-IDF Transformation")
    vectorizer = TfidfVectorizer(
        tokenizer=preprocess_text,
        lowercase=False,
        token_pattern=None
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    idf_terms = vectorizer.get_feature_names_out()
    idf_values = getattr(vectorizer, 'idf_', None)

    if idf_values is not None:
        print(f"  Lexicon size (TF-IDF): {len(idf_terms)}")
        with open('idf_values.csv', 'w', encoding='utf-8') as f:
            f.write('term,idf\n')
            for t, v in zip(idf_terms, idf_values):
                f.write(f"{t},{v:.6f}\n")
        print("  Saved: idf_values.csv")

    # 8) Cosine Distance Calculation
    _print_section("8) Cosine Distance Calculation")
    cosine_dist = pairwise_distances(tfidf_matrix, metric='cosine')

    def save_distance_matrix(matrix: np.ndarray, filename: str, labels: List[str]) -> None:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(',' + ','.join(labels) + '\n')
            for label, row in zip(labels, matrix):
                row_str = ','.join(str(float(x)) for x in row)
                f.write(label + ',' + row_str + '\n')

    save_distance_matrix(np.round(cosine_dist, 4), 'cosine_distances.csv', doc_labels)
    print("  Saved: cosine_distances.csv")
    print(np.round(cosine_dist, 4))

    # 9) Binary Frequency Transformation
    _print_section("9) Binary Frequency Transformation")
    binary_matrix = (tfidf_matrix > 0).toarray().astype(int)
    save_frequency_table(term_counters, vocab_terms, 'frequency_table_binary.csv', binary=True)
    print("  Saved: frequency_table_binary.csv")

    # 10) Jaccard Coefficients Calculation
    _print_section("10) Jaccard Coefficients Calculation")

    def jaccard_similarity_matrix(bin_mat: np.ndarray) -> np.ndarray:
        n = bin_mat.shape[0]
        sim = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                intersection = np.logical_and(bin_mat[i], bin_mat[j]).sum()
                union = np.logical_or(bin_mat[i], bin_mat[j]).sum()
                if union == 0:
                    sim[i, j] = 1.0 if i == j else 0.0
                else:
                    sim[i, j] = intersection / union
        return sim

    jaccard_sim = jaccard_similarity_matrix(binary_matrix)

    def save_matrix(matrix: np.ndarray, filename: str, labels: List[str]) -> None:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(',' + ','.join(labels) + '\n')
            for label, row in zip(labels, matrix):
                row_str = ','.join(f"{float(x):.4f}" for x in row)
                f.write(label + ',' + row_str + '\n')

    save_matrix(jaccard_sim, 'jaccard_coefficients.csv', doc_labels)
    print("  Saved: jaccard_coefficients.csv")
    print(np.round(jaccard_sim, 4))

    # ---- Extra Visualizations ----
    if ENABLE_EXTRAS:
        try:
            from scipy.cluster.hierarchy import linkage, dendrogram
            from scipy.spatial.distance import squareform
            from sklearn.manifold import MDS
            import matplotlib.pyplot as plt

            # Jaccard Dendrogram
            dendro_jac_path = 'dendrogram_jaccard.png'
            condensed_j = squareform(1.0 - jaccard_sim, checks=False)
            Zj = linkage(condensed_j, method='average')
            plt.figure(figsize=(10, 6))
            dendrogram(Zj, labels=doc_labels, leaf_rotation=90)
            plt.title('Hierarchical Clustering (Jaccard)')
            plt.tight_layout()
            plt.savefig(dendro_jac_path, dpi=150)
            plt.close()

            # Cosine MDS
            mds_jac_path = 'mds_jaccard.png'
            mds = MDS(n_components=2, dissimilarity='precomputed', random_state=42)
            coords = mds.fit_transform(cosine_dist)
            plt.figure(figsize=(6, 5))
            plt.scatter(coords[:, 0], coords[:, 1])
            for (x, y), lbl in zip(coords, doc_labels):
                plt.text(x, y, lbl)
            plt.title('MDS (cosine distances)')
            plt.tight_layout()
            plt.savefig(mds_jac_path, dpi=150)
            plt.close()

            # Word Clouds
            try:
                import importlib
                wc_cls = None
                try:
                    _wc_mod = importlib.import_module('wordcloud')
                    wc_cls = getattr(_wc_mod, 'WordCloud', None)
                except Exception:
                    wc_cls = None

                group_defs = {
                    'K': ('Climate', 'wordcloud_climate.png'),
                    'S': ('Sport', 'wordcloud_sport.png'),
                    'P': ('Politics', 'wordcloud_politics.png'),
                }

                for prefix, (title_en, out_path) in group_defs.items():
                    idxs: List[int] = [i for i, k in enumerate(doc_keys) if k.upper().startswith(prefix)]
                    if not idxs:
                        continue
                    agg = Counter()
                    for i in idxs:
                        agg.update(tokens_per_doc[i])
                    if not agg:
                        continue

                    rendered = False
                    if wc_cls is not None and isinstance(wc_cls, type):
                        try:
                            wc = wc_cls(
                                width=1000,
                                height=700,
                                background_color='white',
                                max_words=300,
                                prefer_horizontal=0.9,
                                collocations=False,
                            ).generate_from_frequencies(dict(agg))

                            plt.figure(figsize=(10, 7))
                            plt.imshow(wc, interpolation='bilinear')
                            plt.axis('off')
                            plt.title(f'Word Cloud — {title_en}')
                            plt.tight_layout()
                            plt.savefig(out_path, dpi=150)
                            plt.close()
                            rendered = True
                        except Exception:
                            rendered = False

                    if not rendered:
                        try:
                            _render_tag_cloud_pillow(dict(agg), out_path, title=f'Word Cloud — {title_en}')
                        except Exception:
                            pass
            except Exception:
                pass
        except Exception:
            pass

    print("\nResults saved to files:")
    print("- frequency_table.csv, frequency_table_sqrt.csv, frequency_table_binary.csv")
    print("- idf_values.csv")
    print("- cosine_distances.csv, jaccard_coefficients.csv")
    print("- dendrogram_jaccard.png, mds_jaccard.png")
    print("- wordcloud_climate.png, wordcloud_sport.png, wordcloud_politics.png")


if __name__ == "__main__":
    try:
        main()
    except ValueError as e:
        print(f"Execution error: {e}")