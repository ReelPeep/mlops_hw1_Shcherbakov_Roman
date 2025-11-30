import os
import yaml
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def load_params(params_path: str = "params.yaml"):
    with open(params_path, "r") as f:
        params = yaml.safe_load(f)
    return params


def main():
    params = load_params()
    test_size = params["split"]["test_size"]
    random_state = params["split"]["random_state"]

    # загружаем датасет iris
    iris = load_iris(as_frame=True)
    df = iris.frame  # features + target

    os.makedirs("data/processed", exist_ok=True)

    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df["target"]
    )

    train_df.to_csv("data/processed/train.csv", index=False)
    test_df.to_csv("data/processed/test.csv", index=False)

    print("Данные сохранены в data/processed/train.csv и data/processed/test.csv")


if __name__ == "__main__":
    main()
