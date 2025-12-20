#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Assignment-1 for a selected protein:
TTN (titin) isoform IC [Homo sapiens], NCBI: NP_078966.3.

- Downloads FASTA via NCBI E-utilities (EFetch)
- Builds a 1st-order transition matrix for 20 Amino Acids (AA)
- Calculates Shannon Entropy (H) and Predictive Capacity (C = 1 - H/log2(20))
- Saves CSV files: counts and probabilities (including a P.C. column)
"""

import math, csv, time, requests, os
from typing import Optional

ACCESSION = "NP_078966.3"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
AA20 = "ACDEFGHIKLMNPQRSTVWY"  # 20 standard amino acids

# Optional: provide email/api_key for NCBI rate limit compliance
EMAIL: Optional[str] = None  # e.g., "your_email@example.com"
API_KEY: Optional[str] = None
TOOL = "protein_markov_analysis"


def _get_session():
    s = requests.Session()
    ua = f"{TOOL}/1.0"
    if EMAIL:
        ua += f" (+mailto:{EMAIL})"
    s.headers.update({"User-Agent": ua})
    s.timeout = 60
    return s


def _efetch_by_id(session: requests.Session, id_value: str) -> requests.Response:
    params = {
        "db": "protein",
        "id": id_value,
        "rettype": "fasta",
        "retmode": "text",
    }
    if EMAIL: params["email"] = str(EMAIL)
    if API_KEY: params["api_key"] = str(API_KEY)
    return session.get(EUTILS + "efetch.fcgi", params=params)


def _efetch_by_id_acc(session: requests.Session, id_value: str) -> requests.Response:
    params = {
        "db": "protein",
        "id": id_value,
        "idtype": "acc",
        "rettype": "fasta",
        "retmode": "text",
    }
    if EMAIL: params["email"] = str(EMAIL)
    if API_KEY: params["api_key"] = str(API_KEY)
    return session.get(EUTILS + "efetch.fcgi", params=params)


def _esearch_get_uid(session: requests.Session, term: str) -> Optional[str]:
    params = {
        "db": "protein",
        "term": term,
        "retmode": "json",
    }
    if EMAIL: params["email"] = str(EMAIL)
    if API_KEY: params["api_key"] = str(API_KEY)
    r = session.get(EUTILS + "esearch.fcgi", params=params)
    r.raise_for_status()
    try:
        data = r.json()
        ids = data.get("esearchresult", {}).get("idlist", [])
        return ids[0] if ids else None
    except Exception:
        return None


def fetch_fasta(accession: str) -> str:
    """
    Fetches FASTA from NCBI with retry logic and local caching.
    """
    cache_path = f"{accession}.fasta"
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return f.read()

    s = _get_session()

    def try_request(func, *args, retries=2, sleep=0.5):
        last_exc = None
        for attempt in range(retries + 1):
            try:
                r = func(*args)
                if r.status_code == 200 and r.text and r.text.lstrip().startswith(">"):
                    return r
                last_exc = requests.HTTPError(f"HTTP {r.status_code}: {r.text[:200]}")
            except Exception as e:
                last_exc = e
            time.sleep(sleep)
        if last_exc:
            raise last_exc
        raise RuntimeError("NCBI request failed")

    try:
        # Attempt 1: Direct fetch
        r = try_request(_efetch_by_id, s, accession)
    except Exception as e1:
        try:
            # Attempt 2: Fetch with idtype=acc
            r = try_request(_efetch_by_id_acc, s, accession)
        except Exception as e2:
            # Attempt 3: Search for UID first
            uid = _esearch_get_uid(s, f"{accession}[Accession]")
            if not uid:
                raise SystemExit(f"Could not find record for {accession}.\nErrors: {e1}, {e2}")
            r = try_request(_efetch_by_id, s, uid)

    fasta_text = r.text
    if not fasta_text.lstrip().startswith(">"):
        raise SystemExit(f"NCBI response is not valid FASTA format.")

    with open(cache_path, "w", encoding="utf-8") as f:
        f.write(fasta_text)

    time.sleep(0.34)  # Respect NCBI 3 RPS limit
    return fasta_text


def parse_seq(fasta_text: str, alphabet: str = AA20) -> str:
    lines = fasta_text.splitlines()
    seq = "".join(line.strip() for line in lines if not line.startswith(">")).upper()
    return "".join([aa for aa in seq if aa in alphabet])


def get_transition_counts(seq: str, alphabet: str = AA20):
    idx = {aa: i for i, aa in enumerate(alphabet)}
    n = len(alphabet)
    matrix = [[0] * n for _ in range(n)]
    for a, b in zip(seq, seq[1:]):
        if a in idx and b in idx:
            matrix[idx[a]][idx[b]] += 1
    return matrix


def normalize_rows(matrix):
    probs = []
    for row in matrix:
        total = sum(row)
        probs.append([count / total if total > 0 else 0.0 for count in row])
    return probs


def calculate_entropy(prob_row):
    nonzero = [p for p in prob_row if p > 0]
    if not nonzero:
        return float("nan")
    return -sum(p * math.log2(p) for p in nonzero)


def get_predictive_capacity(probs, alphabet: str = AA20):
    log_n = math.log2(len(alphabet))
    capacities = []
    for row in probs:
        h = calculate_entropy(row)
        capacities.append(float("nan") if math.isnan(h) else 1 - (h / log_n))
    return capacities


def save_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if header: writer.writerow(header)
        writer.writerows(rows)


def main():
    print(f"Fetching FASTA for {ACCESSION}...")
    fasta = fetch_fasta(ACCESSION)
    sequence = parse_seq(fasta)
    print(f"Sequence length (filtered for 20 AA): {len(sequence)} residues")

    if len(sequence) < 2:
        raise SystemExit("Sequence too short for transition analysis.")

    # Calculate Matrix and Stats
    counts = get_transition_counts(sequence)
    probs = normalize_rows(counts)
    cap = get_predictive_capacity(probs)

    # Prepare data for CSV
    header_counts = [""] + list(AA20)
    rows_counts = [[AA20[i]] + counts[i] for i in range(len(AA20))]

    header_probs = [""] + list(AA20) + ["P.C."]
    rows_probs = [
        [AA20[i]] + [f"{p:.6f}" for p in probs[i]] + [f"{cap[i]:.6f}" if not math.isnan(cap[i]) else "NaN"]
        for i in range(len(AA20))
    ]

    # Save outputs
    save_csv("ttn_transition_counts.csv", header_counts, rows_counts)
    save_csv("ttn_transition_probs.csv", header_probs, rows_probs)

    # Display Top 20 transitions
    flat_list = []
    for i, a in enumerate(AA20):
        for j, b in enumerate(AA20):
            if counts[i][j] > 0:
                flat_list.append((a, b, counts[i][j], probs[i][j]))

    flat_list.sort(key=lambda x: x[2], reverse=True)

    print("\nTop 20 observed transitions:")
    for a, b, count, p in flat_list[:20]:
        print(f"{a} -> {b}: {count} (prob={p:.4f})")

    print("\nFiles generated successfully:")
    print("  - ttn_transition_counts.csv")
    print("  - ttn_transition_probs.csv (includes Predictive Capacity column)")


if __name__ == "__main__":
    main()