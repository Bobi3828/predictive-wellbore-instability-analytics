from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier


def train_models(
    X_train,
    y_train
):

    models = {}

    # Class Imbalance Handling

    positive_count = sum(y_train == 1)

    negative_count = sum(y_train == 0)

    scale_pos_weight = (
        negative_count /
        positive_count
    )

    # Logistic Regression

    logistic_model = Pipeline([

        (
            "scaler",
            StandardScaler()
        ),

        (
            "classifier",
            LogisticRegression(
                random_state=42,
                max_iter=5000,
                class_weight="balanced"
            )
        )
    ])

    logistic_model.fit(
        X_train,
        y_train
    )

    models[
        "Logistic Regression"
    ] = logistic_model

   
    # Random Forest

    rf_model = RandomForestClassifier(

        n_estimators=300,

        max_depth=10,

        min_samples_split=5,

        min_samples_leaf=2,

        class_weight="balanced",

        random_state=42
    )

    rf_model.fit(
        X_train,
        y_train
    )

    models[
        "Random Forest"
    ] = rf_model


    
    # XGBoost

    xgb_model = XGBClassifier(

        n_estimators=300,

        max_depth=5,

        learning_rate=0.05,

        subsample=0.8,

        colsample_bytree=0.8,

        scale_pos_weight=scale_pos_weight,

        random_state=42,

        eval_metric="logloss"
    )

    xgb_model.fit(
        X_train,
        y_train
    )

    models[
        "XGBoost"
    ] = xgb_model

    return models