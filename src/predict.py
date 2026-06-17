import joblib
import numpy as np

model = joblib.load("../models/best_model.pkl")
scaler = joblib.load("../models/scaler.pkl")


def predict_machine_status(
        type_value,
        air_temp,
        process_temp,
        rotational_speed,
        torque,
        tool_wear
):
    input_data = np.array([
        [
            type_value,
            air_temp,
            process_temp,
            rotational_speed,
            torque,
            tool_wear
        ]
    ])

    scaled_input = scaler.transform(
        input_data
    )
    prediction = model.predict(
        scaled_input
    )[0]

    probability = model.predict_proba(
        scaled_input
    )[0]

    return prediction, probability


def interpret_prediction(prediction):

    if prediction == 0:
        return "Machine Healthy"
    elif prediction == 1:
        return "Needs Maintenance Soon"
    else:
        return "High Failure Probability"


if __name__ == "__main__":
    prediction, probability = predict_machine_status(
        type_value=1,       
        air_temp=300.5,
        process_temp=310.2,
        rotational_speed=1500,
        torque=42.5,
        tool_wear=180
    )

    result = interpret_prediction(
        prediction
    )

    print("\nPrediction Result:")
    print(result)

    print("\nProbability Scores:")
    print(probability)