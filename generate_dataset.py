import numpy as np
import pandas as pd

# Reproducibility

rng = np.random.default_rng(42)

n_records = 2500

# Generate Operational Parameters

df = pd.DataFrame({

    "mud_weight":
    rng.normal(
        11.8,
        0.9,
        n_records
    ),

    "pv":
    rng.normal(
        28,
        4,
        n_records
    ),

    "yp":
    rng.normal(
        22,
        4,
        n_records
    ),

    "fluid_loss":
    rng.normal(
        6,
        1.5,
        n_records
    ),

    "ecd":
    rng.normal(
        12.1,
        0.8,
        n_records
    ),

    "rop":
    rng.normal(
        34,
        8,
        n_records
    ),

    "torque":
    rng.normal(
        15000,
        2500,
        n_records
    ),

    "rpm":
    rng.normal(
        120,
        15,
        n_records
    ),

    "depth":
    rng.integers(
        1000,
        5000,
        n_records
    )
})

# Observable Geological Indicator

df["formation_reactivity"] = rng.uniform(
    0,
    1,
    n_records
)

# Hidden Geological Factor

hidden_geology_factor = rng.uniform(
    0,
    1,
    n_records
)

# Continuous Risk Components

mud_weight_risk = np.maximum(
    0,
    11.2 - df["mud_weight"]
)

fluid_loss_risk = np.maximum(
    0,
    df["fluid_loss"] - 5
)

rop_risk = np.maximum(
    0,
    df["rop"] - 35
)

torque_risk = np.maximum(
    0,
    df["torque"] - 15000
) / 5000

# Combined Risk Score

risk_score = (

    0.45 * mud_weight_risk +

    0.35 * fluid_loss_risk +

    0.15 * rop_risk +

    0.25 * torque_risk +

    0.30 * df["formation_reactivity"] +

    0.10 * hidden_geology_factor

)

# Operational Uncertainty

noise = rng.normal(
    0,
    0.25,
    n_records
)

probability = risk_score + noise

# Create Target Variable


df["instability_event"] = (
    probability > 1.05
).astype(int)

# Introduce Missing Values


for col in [

    "pv",
    "yp",
    "fluid_loss"

]:

    missing_rows = rng.choice(
        df.index,
        30,
        replace=False
    )

    df.loc[
        missing_rows,
        col
    ] = np.nan

# Save Dataset

df.to_csv(
    "wellbore_instability.csv",
    index=False
)

# Diagnostics                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           

print("\nDataset Generated")
print(df.head())

print("\nClass Distribution")
print(
    df["instability_event"]
    .value_counts(normalize=True)
)

print("\nCorrelation with Target")
print(
    df.corr(
        numeric_only=True
    )["instability_event"]
    .sort_values(
        ascending=False
    )
)