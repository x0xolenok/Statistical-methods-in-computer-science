#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RGZ2 — Automated calculation of Pr(O|λ) using the Forward Algorithm.
Inputs are parsed from a specific student row in an Excel file.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json

# ==============================
# 🔧 User Settings
# ==============================
EXCEL_PATH = "RGZ2.xlsx"  # Path to your Excel file
STUDENT_NAME = "HORA Mykola Mykolaiovych"  # Your Name (as it appears in Excel)
SHEET_NAME = "DataSheet"  # Name of the Excel sheet
OUTPUT_DIR = "rgz2_output"  # Directory to save results


# ==============================

def find_student_index(df, name):
    """Finds the row index of the student in the first column."""
    names_col = df.iloc[:, 0].astype(str).str.strip()
    # Exact match
    exact = df.index[names_col == name].tolist()
    if exact:
        return exact[0]
    # Partial match
    partial = df.index[names_col.str.contains(name, case=False, na=False)].tolist()
    if partial:
        return partial[0]
    raise ValueError(f"Student '{name}' not found in the spreadsheet.")


def parse_student_data(df, idx):
    """
    Parses Observations (O), State Transitions (A),
    Emission Probabilities (B), and Initial Distribution (pi).
    """
    # Parse the first row of data for the student
    first_row_vals = df.iloc[idx + 1, 2:].dropna().tolist()
    observations, data_tail = [], []

    for x in first_row_vals:
        val = float(x)
        # Observations are usually integers (e.g., symbols 1-50)
        if val.is_integer() and 1 <= val <= 50 and len(data_tail) == 0:
            observations.append(int(val))
        else:
            data_tail.append(val)

    # Determine N (states) and M (observation symbols) based on matrix dimensions
    next_row_vals = [float(v) for v in df.iloc[idx + 2, 2:].values if pd.notna(v)]
    L = len(next_row_vals)
    total_tail = len(data_tail)
    N = total_tail - L
    M = L - N

    # Reconstruct Matrices
    A = np.zeros((N, N))
    B = np.zeros((N, M))

    # Fill first row of A and B and the pi vector from the data_tail
    A[0, :] = data_tail[:N]
    B[0, :] = data_tail[N:N + M]
    pi = np.array(data_tail[N + M:N + M + N])

    # Fill remaining rows of A and B
    for i in range(1, N):
        row_vals = [float(v) for v in df.iloc[idx + 1 + i, 2:].values if pd.notna(v)]
        A[i, :] = row_vals[:N]
        B[i, :] = row_vals[N:]

    return np.array(observations, int), A, B, pi


def forward_algorithm(A, B, pi, O):
    """
    Calculates alpha (forward variables) and total probability.
    Note: O values are shifted by -1 to be used as array indices.
    """
    obs_indices = np.array(O) - 1
    N = A.shape[0]
    T = len(obs_indices)

    alpha = np.zeros((N, T))

    # 1. Initialization
    alpha[:, 0] = pi * B[:, obs_indices[0]]

    # 2. Induction
    for t in range(1, T):
        alpha[:, t] = (alpha[:, t - 1].dot(A)) * B[:, obs_indices[t]]

    # 3. Termination
    total_prob = alpha[:, -1].sum()
    return alpha, float(total_prob)


def main():
    path = Path(EXCEL_PATH)
    if not path.exists():
        print(f"Error: File {EXCEL_PATH} not found.")
        return

    # Load data
    df = pd.read_excel(path, sheet_name=SHEET_NAME)
    student_idx = find_student_index(df, STUDENT_NAME)
    O, A, B, pi = parse_student_data(df, student_idx)

    # Calculation
    alpha, prob = forward_algorithm(A, B, pi, O)

    # Setup Output
    out_path = Path(OUTPUT_DIR)
    out_path.mkdir(exist_ok=True)

    # Save CSVs
    pd.DataFrame(A).to_csv(out_path / "matrix_A.csv", index=False, header=False)
    pd.DataFrame(B).to_csv(out_path / "matrix_B.csv", index=False, header=False)
    pd.DataFrame({"pi": pi}).to_csv(out_path / "vector_pi.csv", index=False)
    pd.DataFrame({"Observation": O}).to_csv(out_path / "observations.csv", index=False)
    pd.DataFrame(alpha).to_csv(out_path / "alpha_table.csv", index=False, header=False)

    # Summary
    summary = {
        "student": STUDENT_NAME,
        "num_states_N": A.shape[0],
        "num_symbols_M": B.shape[1],
        "sequence_length_T": len(O),
        "probability_Pr(O|lambda)": prob,
    }

    with open(out_path / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=4)

    print("\n=== HMM Forward Results ===")
    print(json.dumps(summary, indent=4, ensure_ascii=False))
    print(f"\nAll files successfully saved to: {out_path.resolve()}")


if __name__ == "__main__":
    main()