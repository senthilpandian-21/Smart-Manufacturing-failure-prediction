from preprocess import preprocess_pipeline
from sklearn.ensemble import (RandomForestClassifier,GradientBoostingClassifier,AdaBoostClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score,classification_report,confusion_matrix)
from xgboost import XGBClassifier
import joblib
import pandas as pd


def train_models():
    X_train, X_test, y_train, y_test = preprocess_pipeline()

    models = {

        "Random Forest":
            RandomForestClassifier(
                n_estimators=100,
                random_state=42
            ),

        "Decision Tree":
            DecisionTreeClassifier(
                random_state=42
            ),

        "Logistic Regression":
            LogisticRegression(
                max_iter=1000
            ),

        "Gradient Boosting":
            GradientBoostingClassifier(
                n_estimators=100
            ),

        "AdaBoost":
            AdaBoostClassifier(
                n_estimators=100
            ),

        "XGBoost":
            XGBClassifier(
                eval_metric="logloss"
            )
    }

    results = {}

    best_model = None
    best_accuracy = 0
    best_model_name = None

    print("\nTraining Started...\n")

    for model_name, model in models.items():

        print(f"Training {model_name}...")
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = accuracy_score(
            y_test,
            predictions
        )

        results[model_name] = accuracy

        print(
            f"{model_name} Accuracy: {accuracy:.4f}"
        )

        print(
            classification_report(
                y_test,
                predictions
            )
        )

        print(
            confusion_matrix(
                y_test,
                predictions
            )
        )

        print("-" * 50)
        if accuracy > best_accuracy:

            best_accuracy = accuracy
            best_model = model
            best_model_name = model_name
    joblib.dump(
        best_model,
        f"../models/best_model.pkl"
    )

    print(
        f"\nBest Model: {best_model_name}"
    )

    print(
        f"Best Accuracy: {best_accuracy:.4f}"
    )
    results_df = pd.DataFrame(
        results.items(),
        columns=["Model", "Accuracy"]
    )

    results_df.to_csv(
        "../results/model_results.csv",
        index=False
    )

    return results


if __name__ == "__main__":

    train_models()