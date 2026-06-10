from sklearn.metrics import (

    accuracy_score,

    precision_score,

    recall_score,

    f1_score,

    roc_auc_score,

    confusion_matrix,

    classification_report
)


def evaluate_model(

    model,

    X_test,

    y_test
):

    predictions = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    results = {

        "accuracy":

        round(
            accuracy_score(
                y_test,
                predictions
            ),
            3
        ),

        "precision":

        round(
            precision_score(
                y_test,
                predictions,
                zero_division=0
            ),
            3
        ),

        "recall":

        round(
            recall_score(
                y_test,
                predictions,
                zero_division=0
            ),
            3
        ),

        "f1":

        round(
            f1_score(
                y_test,
                predictions,
                zero_division=0
            ),
            3
        ),

        "roc_auc":

        round(
            roc_auc_score(
                y_test,
                probabilities
            ),
            3
        )
    }

    print("\nConfusion Matrix")

    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )

    print("\nClassification Report")

    print(
        classification_report(
            y_test,
            predictions,
        zero_division=0
        )
    )

    return results