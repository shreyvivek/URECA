import pandas as pd
import numpy as np
from scipy.stats import spearmanr
import os

CSV_PATH = "outputs/final_alpha_weighted/adaptive_weighted_probe_summary.csv"

if not os.path.exists(CSV_PATH):
    print(f"Error: CSV file not found at {CSV_PATH}")
    exit(1)

df = pd.read_csv(CSV_PATH)

ARCHS = ["small", "medium", "large"]

results = []

# Group by alpha and probe budget
for (alpha, probe), g in df.groupby(["alpha", "probe_budget"]):
    
    # For Spearman correlation, we need early and final PDE losses for all architectures
    # The CSV has early PDE losses for all architectures in each row
    # But only final PDE loss for the selected architecture per row
    
    # Get the first row (should have same early losses across all rows for same (alpha, probe))
    first_row = g.iloc[0]
    
    # Collect early PDE losses for all architectures (same across rows)
    early_pde_losses = {}
    for arch in ARCHS:
        early_pde_losses[arch] = first_row[f"early_eqn_{arch}"]
    
    # Collect final PDE losses - need to find final_eqn for each architecture
    # If we have multiple rows (different selections), collect from those
    # Otherwise, we only have final for the selected architecture
    final_pde_losses = {}
    
    for _, row in g.iterrows():
        selected = row["selected_arch"]
        final_pde_losses[selected] = row["final_eqn"]
    
    # Now build arrays for correlation (need all three architectures)
    early_pde = []
    final_pde = []
    
    for arch in ARCHS:
        early_pde.append(early_pde_losses[arch])
        if arch in final_pde_losses:
            final_pde.append(final_pde_losses[arch])
        else:
            # If we don't have final PDE for this architecture, we can't compute correlation
            final_pde.append(np.nan)
    
    # Convert to arrays
    early_pde = np.array(early_pde)
    final_pde = np.array(final_pde)
    
    # Check if we have final PDE losses for all architectures
    if np.isnan(final_pde).any():
        # Missing final PDE for some architectures - can't compute full correlation
        rho, pval = np.nan, np.nan
        note = f"Missing final PDE for: {[ARCHS[i] for i in np.where(np.isnan(final_pde))[0]]}"
    else:
        # Compute Spearman correlation
        rho, pval = spearmanr(early_pde, final_pde)
        note = "All architectures have final PDE loss"
    
    results.append({
        "alpha": alpha,
        "probe_budget": probe,
        "spearman_rho": rho,
        "p_value": pval,
        "early_pde_small": early_pde_losses["small"],
        "early_pde_medium": early_pde_losses["medium"],
        "early_pde_large": early_pde_losses["large"],
        "final_pde_small": final_pde_losses.get("small", np.nan),
        "final_pde_medium": final_pde_losses.get("medium", np.nan),
        "final_pde_large": final_pde_losses.get("large", np.nan),
        "note": note
    })

summary = pd.DataFrame(results).sort_values(["alpha", "probe_budget"])

print("\n" + "="*80)
print("Spearman Rank Correlation (Early PDE vs Final PDE)")
print("="*80)
print(f"\nData source: {CSV_PATH}\n")
print(summary.to_string(index=False))
print("\n" + "="*80)

# Save to CSV
output_path = "outputs/spearman_pde_correlation.csv"
os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
summary[["alpha", "probe_budget", "spearman_rho", "p_value"]].to_csv(
    output_path, index=False
)
print(f"\nResults saved to: {output_path}\n")
