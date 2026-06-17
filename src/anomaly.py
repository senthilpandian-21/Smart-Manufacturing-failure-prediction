import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def load_data():

    df = pd.read_csv(
        "D:\\NEW_VOLUME_E\\METI_PROJECT\\data\\ai4i2020.csv"
    )

    # remove columns we don't want
    drop_columns = [

        "UDI",

        "Product ID",

        "Machine failure",

        "TWF",

        "HDF",

        "PWF",

        "OSF",

        "RNF"
    ]

    for col in drop_columns:

        if col in df.columns:

            df.drop(
                col,
                axis=1,
                inplace=True
            )

    # encode type column
    if "Type" in df.columns:

        mapping = {

            "L": 0,

            "M": 1,

            "H": 2
        }

        df["Type"] = df["Type"].map(
            mapping
        )

    print(df.columns)

    return df

def train_anomaly_model():

    df = load_data()
    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(
        df
    )

    model = IsolationForest(

        contamination=0.05,

        random_state=42
    )

    model.fit(
        scaled_data
    )

    joblib.dump(

        model,

        "../models/anomaly_model.pkl"
    )

    joblib.dump(

        scaler,

        "../models/anomaly_scaler.pkl"
    )

    print(
        "Anomaly Model Trained Successfully"
    )

    return model


def detect_anomaly(
        input_data
):

    model = joblib.load(
        "../models/anomaly_model.pkl"
    )

    scaler = joblib.load(
        "../models/anomaly_scaler.pkl"
    )

    scaled_input = scaler.transform(
        [input_data]
    )

    prediction = model.predict(
        scaled_input
    )[0]

    if prediction == 1:

        return "Normal Machine Behavior"

    else:

        return "Abnormal Behavior Detected"


if __name__ == "__main__":

    train_anomaly_model()
    sample_data = [1, 305, 315, 3000, 80, 250]

    result = detect_anomaly(sample_data )

    print("\nResult:")

    print(result)