
from pydantic import BaseModel, Field, field_validator
from typing import Literal


class PatientInput(BaseModel):

    model_config = {
        "extra": "forbid",
        "json_schema_extra": {
            "examples": [
                {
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
            ]
        }
    }

    gender: Literal["Male", "Female", "Other"]

    age: float = Field(ge=0, le=120)

    hypertension: Literal[0, 1]

    heart_disease: Literal[0, 1]

    ever_married: Literal["Yes", "No"]

    work_type: Literal[
        "Private",
        "Self_employed",
        "Govt_job",
        "children",
        "Never_worked"
    ]

    Residence_type: Literal["Rural", "Urban"]

    avg_glucose_level: float = Field(gt=0)

    bmi: float | None = Field(default=None, gt=0)

    smoking_status: Literal[
        "formerly smoked",
        "never smoked",
        "smokes",
        "Unknown"
    ]

    @field_validator(
        "gender",
        "ever_married",
        "work_type",
        "Residence_type",
        "smoking_status",
        mode="before"
    )
    @classmethod
    def capitalize_categories(cls, value):

        if isinstance(value, str):

            normalized = value.strip().lower()

            category_mapping = {
                "male": "Male",
                "female": "Female",
                "other": "Other",
                "yes": "Yes",
                "no": "No",
                "private": "Private",
                "self-employed": "Self_employed",
                "self_employed": "Self_employed",
                "govt_job": "Govt_job",
                "children": "children",
                "never_worked": "Never_worked",
                "urban": "Urban",
                "rural": "Rural",
                "formerly smoked": "formerly smoked",
                "never smoked": "never smoked",
                "smokes": "smokes",
                "unknown": "Unknown"
            }

            return category_mapping.get(normalized, value.strip())

        return value
