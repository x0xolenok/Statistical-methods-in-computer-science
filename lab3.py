#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RGZ3 — Viterbi Algorithm (Textbook/PDF style):
- Parses HMM parameters (A, B, pi) and observations (O) from Excel by Student Name.
- Implements Viterbi using both log-space (numerical stability) and linear space.
- ψ matrix uses 1-based indexing for states (ψ_{j,1} = 0; for t>=2 ψ_{j,t} ∈ {1..N}).
- Outputs results to CSV, JSON, and a summary report.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json

# ==============================
# 🔧 User Configuration
# ==============================
EXCEL_PATH = "RGZ3.xlsx"  # Path to the source Excel file
SHEET_NAME = "Datasheet"  # Name of the worksheet
STUDENT_NAME = "HORA Mykola Mykolaiovych"  # Name to search in column 1
OUTPUT_DIR = "rgz3_results"  # Directory for output files
NORMALIZE = False  # Set to True to force-normalize rows of A, B, and pi
STOCH_TOL = 1e-6  # Tolerance for stochasticity check (sum to 1)


# ==============================

def find_student_index(df: pd.DataFrame, name: str) -> int:
    """Locates the row index for the given student name."""
    col = df.iloc[:, 0].astype(str).str.strip()
    exact = df.index[col == name].tolist()
    if exact:
        return exact[0]
    partial = df.index[col.str.contains(name, case=False, na=False)].tolist()
    if partial:
        return partial[0]
    raise ValueError(f"Student '{name}' not found.")


def parse_student_data(df: pd.DataFrame, idx: int):
    """
    Parses data based on the specific RGZ format:
    Row idx+1: Observations (O), then tail containing A[0,*], B[0,*], pi[*].
    Remaining rows: Remaining rows of A and B matrices.
    """
    first_row = df.iloc[idx + 1, 2:].dropna().tolist()

    obs, tail = [], []
    for x in first_row:
        xf = float(x)
        if xf.is_integer() and 1 <= xf <= 50 and len(tail) == 0:
            obs.append(int(xf))
        else:
            tail.append(xf)

    next_vals = [float(v) for v in df.iloc[idx + 2, 2:].values if pd.notna(v)]
    L, tail_len = len(next_vals), len(tail)

    N = tail_len - L
    M = L - N

    A = np.zeros((N, N), dtype=float)
    B = np.zeros((N, M), dtype=float)
    A[0, :] = tail[:N]
    B[0, :] = tail[N:N + M]
    pi = np.array(tail[N + M:N + M + N], dtype=float)

    for i in range(1, N):
        vals = [float(v) for v in df.iloc[idx + 1 + i, 2:].values if pd.notna(v)]
        A[i, :] = vals[:N]
        B[i, :] = vals[N:N + M]

    return np.array(obs, dtype=int), A, B, pi


def viterbi_algorithm(A: np.ndarray, B: np.ndarray, pi: np.ndarray, O_1based: np.ndarray):
    """
    Calculates the most likely path Q* and its probability P*.
    Returns:
        delta_log: delta values in log-space
        delta_lin: delta values in linear space
        psi: Backtracking matrix (1-based state labels)
        Q: Optimal state sequence (1-based)
        Pstar: Maximum probability
    """
    N, M = A.shape[0], B.shape[1]
    T = len(O_1based)
    eps = 1e-300

    # Prepare log-matrices for numerical stability
    logA = np.log(np.clip(A, eps, 1.0))
    logB = np.log(np.clip(B, eps, 1.0))
    logpi = np.log(np.clip(pi, eps, 1.0))

    delta_log = np.full((N, T), -np.inf, dtype=float)
    delta_lin = np.zeros((N, T), dtype=float)
    psi = np.zeros((N, T), dtype=int)

    # 1. Initialization (t=1)
    o1 = O_1based[0]
    delta_log[:, 0] = logpi + logB[:, o1 - 1]
    delta_lin[:, 0] = pi * B[:, o1 - 1]
    psi[:, 0] = 0

    # 2. Recursion (t=2..T)
    for t in range(1, T):
        ot = O_1based[t]
        for j in range(N):
            # Log calculation (Stability)
            vals_log = delta_log[:, t - 1] + logA[:, j]
            best_prev_idx = int(np.argmax(vals_log))
            delta_log[j, t] = vals_log[best_prev_idx] + logB[j, ot - 1]

            # Linear calculation & PSI (1-based textbook style)
            vals_lin = delta_lin[:, t - 1] * A[:, j]
            best_prev_idx_lin = int(np.argmax(vals_lin))
            delta_lin[j, t] = vals_lin[best_prev_idx_lin] * B[j, ot - 1]
            psi[j, t] = best_prev_idx_lin + 1

    # 3. Termination
    last_state_idx = int(np.argmax(delta_log[:, T - 1]))
    logP = float(delta_log[last_state_idx, T - 1])
    Pstar = float(np.exp(logP))

    # 4. Path Backtracking
    Q = np.zeros(T, dtype=int)
    Q[T - 1] = last_state_idx + 1
    for t in range(T - 2, -1, -1):
        Q[t] = psi[Q[t + 1] - 1, t + 1]

    return delta_log, delta_lin, psi, Q, Pstar


def main():
    excel = Path(EXCEL_PATH)
    if not excel.exists():
        raise SystemExit(f"File {EXCEL_PATH} not found.")

    df = pd.read_excel(excel, sheet_name=SHEET_NAME)
    idx = find_student_index(df, STUDENT_NAME)
    print(f"✅ Found student: {STUDENT_NAME} at row {idx}")

    O, A, B, pi = parse_student_data(df, idx)
    N, M, T = A.shape[0], B.shape[1], len(O)

    # Calculation
    delta_log, delta_lin, psi_pdf, Q, Pstar = viterbi_algorithm(A, B, pi, O)

    # File Output Setup
    out = Path(OUTPUT_DIR)
    out.mkdir(exist_ok=True, parents=True)

    # Save Results
    pd.DataFrame(A).to_csv(out / "matrix_A.csv", index=False, header=False)
    pd.DataFrame(B).to_csv(out / "matrix_B.csv", index=False, header=False)
    pd.DataFrame(delta_lin).to_csv(out / "delta_linear.csv", index=False, header=False)
    pd.DataFrame(psi_pdf).to_csv(out / "psi_1based.csv", index=False, header=False)
    pd.DataFrame(Q, columns=["HiddenPath_Q"]).to_csv(out / "best_path_Q.csv", index=False)

    summary = {
        "student": STUDENT_NAME,
        "states_N": int(N),
        "observations_T": int(T),
        "max_prob_Pstar": float(Pstar),
        "best_path_Q": Q.tolist()
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n=== Viterbi Results ===")
    print(f"P* = {Pstar:.6e}")
    print(f"Q* = {Q.tolist()[:10]}... (len={len(Q)})")
    print(f"\nFiles saved to: {out.resolve()}")


if __name__ == "__main__":
    main()