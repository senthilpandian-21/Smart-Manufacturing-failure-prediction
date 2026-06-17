import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib


def load_data(file_path):
    df = pd.read_csv(file_path)
    print("Dataset Loaded Successfully")
    print(df.head())

    return df


def clean_data(df):

    drop_columns = [

        "UDI",

        "Product ID",

        "TWF",

        "HDF",

        "PWF",

        "OSF",

        "RNF"
    ]

    for col in drop_columns:

        if col in df.columns:
            df.drop(col,axis=1,inplace=True)
    print("Unnecessary columns removed")

    return df


def handle_missing_values(df):
    print("Missing values:")
    print(df.isnull().sum())
    df.dropna(inplace=True)

    print("Missing values handled")

    return df


def encode_features(df):

    if "Type" in df.columns:
        encoder = LabelEncoder()
        df["Type"] = encoder.fit_transform(df["Type"])
        joblib.dump(encoder, "../models/label_encoder.pkl")
        print("Categorical feature encoded")

    return df


def split_features_target(df):
    X = df.drop("Machine failure", axis=1)
    y = df["Machine failure"]
    return X, y


def scale_data(X_train, X_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, "../models/scaler.pkl")
    print("Scaling completed")

    return X_train_scaled, X_test_scaled


def preprocess_pipeline():
    df = load_data("D:\\NEW_VOLUME_E\\METI_PROJECT\\data\\ai4i2020.csv")
    df = clean_data(df)
    df = handle_missing_values(df)
    df = encode_features(df)
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    X_train_scaled, X_test_scaled = scale_data(
        X_train,
        X_test
    )
    print("Preprocessing Completed")

    return X_train_scaled, X_test_scaled, y_train, y_test


if __name__ == "__main__":

    X_train, X_test, y_train, y_test = preprocess_pipeline()
    print("Train Shape:", X_train.shape)
    print("Test Shape:", X_test.shape)