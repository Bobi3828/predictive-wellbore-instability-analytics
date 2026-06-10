import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


# Ensure output directory exists

os.makedirs(
    "outputs/figures",
    exist_ok=True
)

# Class Distribution

def plot_class_distribution(df):

    plt.figure(figsize=(6, 4))

    sns.countplot(
        x="instability_event",
        data=df
    )

    plt.title(
        "Instability Event Distribution"
    )

    plt.xlabel(
        "Instability Event"
    )

    plt.ylabel(
        "Count"
    )

    plt.savefig(
        "outputs/figures/class_distribution.png",
        bbox_inches="tight"
    )

    plt.close()


# Correlation Heatmap

def plot_correlation(df):

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        df.corr(
            numeric_only=True
        ),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title(
        "Correlation Heatmap"
    )

    plt.savefig(
        "outputs/figures/correlation_heatmap.png",
        bbox_inches="tight"
    )

    plt.close()


# Feature Importance

def plot_feature_importance(
    model,
    feature_names
):

    importance_df = pd.DataFrame({

        "feature":
        feature_names,

        "importance":
        model.feature_importances_
    })

    importance_df = (

        importance_df
        .sort_values(
            by="importance",
            ascending=False
        )
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=importance_df,
        x="importance",
        y="feature"
    )

    plt.title(
        "Random Forest Feature Importance"
    )

    plt.xlabel(
        "Importance Score"
    )

    plt.ylabel(
        "Features"
    )

    plt.tight_layout()

    plt.savefig(
        "outputs/figures/feature_importance.png",
        bbox_inches="tight"
    )

    plt.close()