from fastapi.testclient import TestClient
from app.main import app


client = TestClient(app)

valid_patient = {
    "gender": "Male",
    "age": 67,
    "hypertension": 0,
    "heart_disease": 1,
    "ever_married": "Yes",
    "work_type": "Private",
    "Residence_type": "Urban",
    "avg_glucose_level": 228.69,
    "bmi": None,
    "smoking_status": "formerly smoked"
}



def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Stroke Classification API is Running"
    }


def test_predict_valid_patient():
    response = client.post("/predict", json=valid_patient)

    assert response.status_code == 200

    result = response.json()

    assert result["predicted_class"] in [0, 1]
    assert 0 <= result["class_0_probability"] <= 1
    assert 0 <= result["class_1_probability"] <= 1

    assert abs(
        result["class_0_probability"]
        + result["class_1_probability"]
        - 1
    ) < 1e-6


def test_predict_missing_age():
    patient = valid_patient.copy()
    patient.pop("age")

    response = client.post("/predict", json=patient)

    assert response.status_code == 422



def test_predict_invalid_age():
    patient = valid_patient.copy()
    patient["age"] = 150

    response = client.post("/predict", json=patient)

    assert response.status_code == 422

def test_predict_extra_field():
    patient = valid_patient.copy()
    patient["patient_id"] = 12345

    response = client.post("/predict", json=patient)

    assert response.status_code == 422


def test_predict_valid_bmi():
    patient = valid_patient.copy()
    patient["bmi"] = 28.5

    response = client.post("/predict", json=patient)

    assert response.status_code == 200

    result = response.json()

    assert result["predicted_class"] in [0, 1]


def test_predict_invalid_bmi():
    patient = valid_patient.copy()
    patient["bmi"] = 0

    response = client.post("/predict", json=patient)

    assert response.status_code == 422


def test_predict_invalid_gender():
    patient = valid_patient.copy()
    patient["gender"] = "Unknown"

    response = client.post("/predict", json=patient)

    assert response.status_code == 422


def test_predict_gender_normalization():
    patient = valid_patient.copy()
    patient["gender"] = " male "

    response = client.post("/predict", json=patient)

    assert response.status_code == 200



def test_predict_invalid_glucose():
    patient = valid_patient.copy()
    patient["avg_glucose_level"] = 0

    response = client.post("/predict", json=patient)

    assert response.status_code == 422


def test_predict_negative_age():
    patient = valid_patient.copy()
    patient["age"] = -1

    response = client.post("/predict", json=patient)

    assert response.status_code == 422


def test_predict_age_boundaries():
    for age in [0, 120]:
        patient = valid_patient.copy()
        patient["age"] = age

        response = client.post("/predict", json=patient)

        assert response.status_code == 200



def test_predict_response_structure():
    response = client.post("/predict", json=valid_patient)

    assert response.status_code == 200

    result = response.json()

    assert set(result.keys()) == {
        "predicted_class",
        "class_0_probability",
        "class_1_probability"
    }