import pandas as pd
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def load_data():

    df = pd.read_csv(
        "D:\\NEW_VOLUME_E\\METI_PROJECT\\data\\ai4i2020.csv"
    )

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
    print("Total Features:", len(df.columns))

    return df

def train_cluster_model():

    df = load_data()

    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(
        df
    )

    model = KMeans(

        n_clusters=3,

        random_state=42,

        n_init=10
    )

    clusters = model.fit_predict(
        scaled_data
    )
    df["Cluster"] = clusters

    joblib.dump(

        model,

        "../models/clustering_model.pkl"
    )

    joblib.dump(

        scaler,

        "../models/cluster_scaler.pkl"
    )

    df.to_csv(

        "../results/cluster_results.csv",

        index=False
    )

    print(
        "Clustering Model Trained Successfully"
    )

    print(
        "\nCluster Distribution:"
    )

    print(
        df["Cluster"].value_counts()
    )

    return model


def predict_cluster(input_data):

    model = joblib.load(
        "../models/clustering_model.pkl"
    )

    scaler = joblib.load(
        "../models/cluster_scaler.pkl"
    )

    scaled_input = scaler.transform([input_data])

    cluster = model.predict(scaled_input)[0]

    if cluster == 0:

        return "Normal Operating Machine"

    elif cluster == 1:

        return "Overloaded Machine"

    else:

        return "High Wear Risk Machine"


if __name__ == "__main__":

    train_cluster_model()

    sample_data = [1, 302, 310, 1800, 55, 120]

    result = predict_cluster(
        sample_data
    )

    print(
        "\nCluster Prediction:"
    )

    print(
        result
    )