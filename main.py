import os
import pandas as pd

from src.data_preprocessing import DataPreprocessor
from src.feature_engineering import create_features
from src.model_training import train_models
from src.evaluation import evaluate_model

from src.visualization import (
    plot_class_distribution,
    plot_correlation,
    plot_feature_importance
)

from sklearn.model_selection import train_test_split


def main():

    print("PREDICTIVE WELLBORE INSTABILITY ANALYTICS")

    # CREATE PROJECT DIRECTORIES

    os.makedirs(
        "data/processed",
        exist_ok=True
    )

    os.makedirs(
        "outputs/model_results",
        exist_ok=True
    )

    os.makedirs(
        "outputs/figures",
        exist_ok=True
    )

    # DATA PREPROCESSING

    print("\nLoading and cleaning data...")

    preprocessor = (
        DataPreprocessor(
            "data/raw/wellbore_instability.csv"
        )
        .load_data()
        .clean_data()
    )

    df = preprocessor.get_data()

    print(
        f"Dataset shape: {df.shape}"
    )

    preprocessor.save_clean_data(
        "data/processed/cleaned_instability_data.csv"
    )

    print(
        "Cleaned dataset saved."
    )

    # FEATURE ENGINEERING

    print("\nCreating engineered features...")

    df = create_features(df)

    print(
        "Feature engineering completed."
    )

    # VISUALIZATIONS

    print(
        "\nGenerating visualizations..."
    )

    plot_class_distribution(df)

    plot_correlation(df)

    print(
        "Visualizations saved."
    )

    # TRAIN TEST SPLIT

    target = "instability_event"

    X = df.drop(
        columns=[target]
    )

    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print(
        f"\nTraining Samples: {len(X_train)}"
    )

    print(
        f"Testing Samples: {len(X_test)}"
    )

    # MODEL TRAINING

    print(
        "\nTraining machine learning models..."
    )

    models = train_models(
        X_train,
        y_train
    )

    print(
        "Training completed."
    )

    # MODEL EVALUATION
   
    print("\nMODEL RESULTS")

    results = []

    for model_name, model in models.items():

        print(
            f"\nEvaluating {model_name}..."
        )

        metrics = evaluate_model(
            model,
            X_test,
            y_test
        )

        metrics["model"] = model_name

        results.append(
            metrics
        )

        print(metrics)


    # SAVE RESULTS

    results_df = pd.DataFrame(
        results
    )

    results_df.to_csv(
        "outputs/model_results/model_results.csv",
        index=False
    )

    print(
        "\nModel results saved."
    )

    # FEATURE IMPORTANCE

    if "Random Forest" in models:

        print(
            "\nGenerating feature importance chart..."
        )

        plot_feature_importance(
            models["Random Forest"],
            X.columns
        )

        print(
            "Feature importance chart saved."
        )

    # BEST MODEL

    best_model = results_df.sort_values(
        by="roc_auc",
        ascending=False
    ).iloc[0]

    print("\nBEST MODEL")

    print(
        f"Model: {best_model['model']}"
    )

    print(
        f"Accuracy: {best_model['accuracy']}"
    )

    print(
        f"ROC-AUC: {best_model['roc_auc']}"
    )

    print(
        "\nPipeline completed successfully."
    )


if __name__ == "__main__":
    main()