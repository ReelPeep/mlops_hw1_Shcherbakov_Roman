import os
import yaml
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn


def load_params(params_path: str = "params.yaml"):
    with open(params_path, "r") as f:
        params = yaml.safe_load(f)
    return params


def main():
    params = load_params()
    train_params = params["train"]

    train_path = "data/processed/train.csv"
    test_path = "data/processed/test.csv"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=["target"])
    y_train = train_df["target"]
    X_test = test_df.drop(columns=["target"])
    y_test = test_df["target"]

    model_type = train_params["model_type"]

    mlflow.set_experiment("iris_classification")

    with mlflow.start_run():
        if model_type == "logistic_regression":
            model = LogisticRegression(
                C=train_params["C"],
                max_iter=train_params["max_iter"],
                random_state=train_params["random_state"],
            )
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        # логируем параметры
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("C", train_params["C"])
        mlflow.log_param("max_iter", train_params["max_iter"])
        mlflow.log_param("random_state", train_params["random_state"])

        # логируем метрики
        mlflow.log_metric("accuracy", acc)

        # сохраняем модель локально
        os.makedirs("models", exist_ok=True)
        model_path = "models/model.pkl"
        joblib.dump(model, model_path)

        # логируем модель как артефакт
        mlflow.log_artifact(model_path)

        print(f"Accuracy: {acc:.4f}")
        print(f"Модель сохранена в {model_path}")


if __name__ == "__main__":
    main()
