import argparse
import os

import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def muat_data(data_dir):
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))

    # Semua fitur dijadikan float64 supaya skema input model konsisten
    X_train = train_df.drop(columns="Target").astype("float64")
    y_train = train_df["Target"]
    X_test = test_df.drop(columns="Target").astype("float64")
    y_test = test_df["Target"]
    return X_train, X_test, y_train, y_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--data_dir", type=str, default="students_dropout_preprocessing")
    args = parser.parse_args()

    data_dir = os.path.join(BASE_DIR, args.data_dir)
    X_train, X_test, y_train, y_test = muat_data(data_dir)

    mlflow.autolog()

    # Saat dijalankan lewat "mlflow run", start_run() melanjutkan run
    # yang sudah dibuat oleh MLflow Project.
    with mlflow.start_run():
        model = RandomForestClassifier(
            n_estimators=args.n_estimators, random_state=42
        )
        model.fit(X_train, y_train)

        akurasi_uji = model.score(X_test, y_test)
        print(f"Akurasi data uji: {akurasi_uji:.4f}")


if __name__ == "__main__":
    main()