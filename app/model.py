#Import required libraries
import pandas as pd
import joblib
from pathlib import Path

import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

#Directories
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR/"artifacts"/"xgboost_pipeline.joblib"


try:
    model = joblib.load(MODEL_PATH)

    logger.info("Model loaded successfully")

except FileNotFoundError:
    raise RuntimeError(
         f"Model artifact not found: {MODEL_PATH}"
    )
except Exception as error:
    raise RuntimeError(
        "Failed to load the model artifact."
    ) from error


def predict(patient_data):
    try:
        patient_data = patient_data.copy()
        patient_data["bmi_missing"] = int(patient_data["bmi"] is None)
        patient_df = pd.DataFrame([patient_data])

        predicted_class = model.predict(patient_df)[0]
        probabilities = model.predict_proba(patient_df)[0]
        class_probabilities = dict(zip(model.classes_,probabilities))

        return {
            "predicted_class": int(predicted_class),
            "class_0_probability": float(class_probabilities[0]),
            "class_1_probability": float(class_probabilities[1])
        }

    except Exception as error:
        logger.exception("Prediction failed")

        raise RuntimeError(
            "Prediction failed. Please try again later."
        ) from error