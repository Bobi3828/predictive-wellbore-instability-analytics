import numpy as np


def create_features(df):

    # Rheology relationship

    df["yp_pv_ratio"] = (
        df["yp"] / df["pv"]
    )

    # Hydraulic performance

    df["hydraulic_efficiency"] = (
        df["rop"] / df["ecd"]
    )

    # Torque normalized by depth

    df["depth_normalized_torque"] = (
        df["torque"] / df["depth"]
    )

    # Apparent viscosity

    df["apparent_viscosity"] = (
        df["pv"]
        +
        (df["yp"] / 2)
    )

    # Hole cleaning indicator

    df["hole_cleaning_index"] = (
        df["yp"]
        *
        df["rpm"]
    ) / 100

    # ECD margin

    df["ecd_margin"] = (
        df["ecd"]
        -
        df["mud_weight"]
    )

    return df