#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RGZ4 — Sequential Probability Ratio Test (SPRT).
Automated hypothesis testing for distribution parameters from an Excel dataset.
"""

import math
import sys
from pathlib import Path
import pandas as pd
import csv


# ==============================
# 🔧 Distribution PDFs
# ==============================

def cauchy_pdf(x: float, tau: float, gamma: float) -> float:
    """Cauchy density: f(x; τ, γ) = (1/π) * γ / ((x - τ)² + γ²)"""
    return gamma / (math.pi * ((x - tau) ** 2 + gamma ** 2))


def normal_pdf(x: float, mu: float, sigma: float) -> float:
    """Normal density: f(x; μ, σ) = 1/(σ√(2π)) * exp(-(x - μ)²/(2σ²))"""
    coef = 1.0 / (sigma * math.sqrt(2.0 * math.pi))
    exponent = -((x - mu) ** 2) / (2.0 * sigma ** 2)
    return coef * math.exp(exponent)


def laplace_pdf(x: float, a: float, b: float) -> float:
    """Laplace density: f(x; a, b) = 1/(2b) * exp(-|x - a|/b)"""
    return (1.0 / (2.0 * b)) * math.exp(-abs(x - a) / b)


def beta_pdf(x: float, alpha: float, beta: float) -> float:
    """Beta density: f(x; α, β) = x^(α-1) * (1-x)^(β-1) / B(α, β) for 0 < x < 1"""
    if x <= 0.0 or x >= 1.0:
        return 0.0
    num = x ** (alpha - 1.0) * (1.0 - x) ** (beta - 1.0)
    log_beta_func = math.lgamma(alpha) + math.lgamma(beta) - math.lgamma(alpha + beta)
    beta_func = math.exp(log_beta_func)
    return num / beta_func


# ==============================
# 🧠 Main Analysis Logic
# ==============================

def run_sequential_test(name_query: str, excel_path: str = "RGZ4.xlsx", output_dir: str = "rgz4_results"):
    """
    Performs SPRT for a specific student record.
    Decision boundaries:
    Lower (A) = ln(β / (1 - α)) -> Accept H0
    Upper (B) = ln((1 - β) / α) -> Accept H1
    """
    file_path = Path(excel_path)
    if not file_path.is_file():
        sys.exit(f"File {excel_path} not found.")

    # Load data
    df = pd.read_excel(file_path, header=None)
    header = df.iloc[0]

    # Locate column indices
    try:
        dist_col = header[header == 'Distribution'].index[0]
        q0_col = header[header == 'Q0'].index[0]
        q1_col = header[header == 'Q1'].index[0]
        alpha_col = header[header == 'a'].index[0]
        beta_col = header[header == 'b'].index[0]
        sample_col = header[header == 'Sample'].index[0]
    except IndexError:
        sys.exit('Required columns (Distribution, Q0, Q1, a, b, Sample) not found.')

    # Find Student
    target_row = None
    for i in range(2, len(df)):
        val = df.iat[i, 0]
        if isinstance(val, str) and name_query.strip().lower() in val.lower():
            target_row = df.iloc[i]
            break

    if target_row is None:
        sys.exit(f"Student '{name_query}' not found.")

    # Extract Parameters
    dist_type = str(target_row[dist_col]).strip().lower()
    h0_params = (float(target_row[q0_col]), float(target_row[q0_col + 1]))
    h1_params = (float(target_row[q1_col]), float(target_row[q1_col + 1]))
    alpha_err = float(target_row[alpha_col])
    beta_err = float(target_row[beta_col])

    # Extract Sample
    sample = [float(v) for v in target_row[sample_col:] if pd.notna(v)]

    # PDF Mappings
    pdf_map = {
        'cauchy': cauchy_pdf,
        'normal': normal_pdf,
        'laplace': laplace_pdf,
        'beta': beta_pdf
    }

    # Boundaries
    lower_bound = math.log(beta_err / (1.0 - alpha_err))
    upper_bound = math.log((1.0 - beta_err) / alpha_err)

    cumulative_sum = 0.0
    steps = []
    decision = "Undefined"

    for n, x in enumerate(sample, start=1):
        f0 = pdf_map[dist_type](x, *h0_params)
        f1 = pdf_map[dist_type](x, *h1_params)

        # Log-likelihood ratio calculation
        if f0 > 0 and f1 > 0:
            log_ratio = math.log(f1 / f0)
        elif f0 == 0 and f1 > 0:
            log_ratio = 1000  # Infinity proxy
        elif f1 == 0 and f0 > 0:
            log_ratio = -1000  # -Infinity proxy
        else:
            log_ratio = 0.0

        cumulative_sum += log_ratio

        region = "Continue"
        if cumulative_sum <= lower_bound:
            region = "H0"
            decision = "Accepted H0"
        elif cumulative_sum >= upper_bound:
            region = "H1"
            decision = "Accepted H1"

        steps.append((n, x, cumulative_sum, region))
        if region != "Continue":
            break

    # Console Summary
    print(f"Student: {target_row[0]}")
    print(f"Dist: {dist_type.capitalize()} | Limits: [{lower_bound:.4f}, {upper_bound:.4f}]")
    print("-" * 50)
    print(f"{'Step (ν)':<10} | {'Sum γ(ν)':<20} | {'Decision'}")
    for n, x, cum, reg in steps:
        print(f"{n:<10} | {cum:<20.10f} | {reg}")
    print("-" * 50)
    print(f"Final Conclusion: {decision}")

    # File Export
    out = Path(output_dir)
    out.mkdir(exist_ok=True)
    slug = "".join(c if c.isalnum() else "_" for c in target_row[0]).lower()

    with open(out / f"{slug}_sprt.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Step", "Cumulative_Sum", "Region"])
        for n, x, cum, reg in steps:
            writer.writerow([n, f"{cum:.15f}", reg])


if __name__ == '__main__':
    # Use your name here
    run_sequential_test("Khokhlov Bohdan")