#!/usr/bin/env python3
"""simulate_theoretical_alert_frontier.py

Computes theoretical operating characteristics (Sensitivity, Specificity, PPV, NNE)
across hypothetical discrimination regimes (AUROC 0.55 to 0.90) under the exact
empirical prevalence (pi = 0.694%) and bedside alert budget (10 episodes / 100 pt-days).
"""
import numpy as np
import pandas as pd
import os
from scipy.stats import norm
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("SEPSIS_TIMING_ROOT", Path(__file__).resolve().parents[2]))

def compute_theoretical_alert_frontier(
    prevalence: float = 678 / 97700,
    budget_ep_per_100_pt_days: float = 10.0,
    aurocs = (0.55, 0.60, 0.6326, 0.70, 0.75, 0.80, 0.85, 0.90)
) -> pd.DataFrame:
    # 10 episodes / 100 patient-days in hourly bins:
    # Alert rate per evaluated window = 10 / (100 * 24) = 0.004166667
    alert_rate = budget_ep_per_100_pt_days / (100.0 * 24.0)
    
    rows = []
    c_grid = np.linspace(-4, 5, 200000)
    
    for auc in aurocs:
        d_prime = np.sqrt(2.0) * norm.ppf(auc)
        fpr_grid = norm.sf(c_grid)
        tpr_grid = norm.sf(c_grid - d_prime)
        rate_grid = prevalence * tpr_grid + (1.0 - prevalence) * fpr_grid
        
        best_idx = np.argmin(np.abs(rate_grid - alert_rate))
        se = tpr_grid[best_idx]
        sp = 1.0 - fpr_grid[best_idx]
        rate = rate_grid[best_idx]
        
        tp = prevalence * se
        fp = (1.0 - prevalence) * (1.0 - sp)
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        nne = 1.0 / ppv if ppv > 0 else np.inf
        
        rows.append({
            'AUROC': auc,
            'Sensitivity_%': round(se * 100.0, 2),
            'Specificity_%': round(sp * 100.0, 2),
            'Alert_Rate_%': round(rate * 100.0, 4),
            'Episode_PPV_%': round(ppv * 100.0, 2),
            'NNE': round(nne, 1)
        })
    return pd.DataFrame(rows)

if __name__ == "__main__":
    out_dir = PROJECT_ROOT / "reports" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = compute_theoretical_alert_frontier()
    out_path = out_dir / "TableS5_Theoretical_Alert_Frontier_Simulation.csv"
    df.to_csv(out_path, index=False)
    print("Theoretical Alert Budget Simulation Results:")
    print(df.to_string(index=False))
