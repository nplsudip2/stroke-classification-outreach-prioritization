# Stroke Classification and Capacity-Based Outreach Prioritization

**Author:** Sudip Nepal\
**Focus:** Data Science \| Predictive Modeling \| Healthcare Analytics

## Project Overview

This project evaluates whether machine-learning models can improve the
retrospective identification and prioritization of recorded stroke cases
when outreach capacity is limited.

Using a public stroke dataset containing 5,110 patient records, four
classification approaches are developed and compared:

-   Age-only Logistic Regression (baseline)
-   Full Logistic Regression
-   Random Forest
-   XGBoost

The analysis emphasizes ranking performance and the number of recorded
stroke cases captured at different outreach capacity levels.

## Business Question

When an organization can contact only a limited percentage of patients,
which model ranks patients with recorded stroke status most effectively?

## Methodology

1.  **Data understanding:** Review the target distribution, data
    quality, and missing values.
2.  **Feature preparation:** Create a BMI missingness indicator and
    apply separate preprocessing pipelines for Logistic Regression and
    tree-based models. Imputation, scaling, and categorical encoding are
    incorporated into the pipelines.
3.  **Model development:** Train four classification models and compare
    them using stratified cross-validation.
4.  **Hyperparameter optimization:** Use randomized search with Average
    Precision as the primary selection metric.
5.  **Final evaluation:** Evaluate the selected models on a held-out
    test set using Average Precision, ROC-AUC, and Brier Score.
6.  **Capacity-based prioritization:** Rank test-set observations by
    predicted probability and assess case capture at outreach capacities
    from 5% to 30%.
7.  **Explainability:** Use SHAP to examine global feature contributions
    for the XGBoost model.

## Dataset

This project uses the **Stroke Prediction Dataset** published by `fedesoriano` on Kaggle.

**Source:** [Kaggle – Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)

The dataset contains 5,110 records and includes demographic and health-related features. The target variable, `stroke`, represents previously recorded stroke status.

### Download and setup

1. Download the dataset directly from the Kaggle source above.
2. Extract the CSV file.
3. Place `healthcare-dataset-stroke-data.csv` in the project root directory.

The dataset file is excluded from this repository. It is not distributed with the project; users should obtain it directly from the original source and review its applicable terms before use.

## Key Results

### Held-out test-set performance

  Model                            Average Precision      ROC-AUC   Brier Score
  ------------------------------ ------------------- ------------ -------------
  XGBoost                                 **0.2581**   **0.8438**        0.0418
  Full Logistic Regression                    0.2569       0.8417    **0.0411**
  Random Forest                               0.2176       0.8366        0.0424
  Age-only Logistic Regression                0.1969       0.8342        0.0416

### Outreach capacity results

-   **10% capacity:** XGBoost selected 103 patients and captured 28 of
    the 50 recorded stroke cases (56% recall), with 27.18% precision and
    approximately 5.56× lift.
-   **20% capacity:** Random Forest captured 39 of 50 recorded cases
    (78% recall).
-   **30% capacity:** XGBoost and Full Logistic Regression each captured
    41 of 50 recorded cases (82% recall).

The strongest model depends on the available outreach capacity. XGBoost
performed best at 10%, while Random Forest captured the most cases at
20%.

## Model Explainability

SHAP analysis identified age as the dominant contributor to XGBoost
predictions, followed by average glucose level and BMI missingness.
Hypertension and BMI also contributed to model output.

SHAP values describe model contributions and associations; they do not
establish causal relationships.

## How to Run

1.  Clone or download this repository.

2.  Create and activate a Python virtual environment.

3.  Install dependencies:

    ``` bash
    pip install -r requirements-dev.txt
    ```

4.  Place the dataset CSV in the project directory, or update the
    notebook's data path.

5.  Open the notebook:

    ``` bash
    jupyter lab
    ```

6.  Run the notebook cells in order.

## Limitations and Appropriate Use

-   The target represents recorded stroke status in the dataset, not
    future stroke events.
-   This is a retrospective classification and outreach-prioritization
    simulation. It does not estimate prospective stroke risk or
    demonstrate that outreach prevents strokes.
-   The dataset is relatively small and the target is imbalanced.
-   BMI missingness may reflect data collection or documentation
    patterns.
-   Results require validation on larger, representative, longitudinal
    data before any clinical application.
-   Model performance on this dataset should not be interpreted as
    clinical effectiveness.

## Conclusion

This project demonstrates an end-to-end workflow for imbalanced
classification, model comparison, explainability, and capacity-based
prioritization. The results show why model selection should consider
operational constraints in addition to conventional evaluation metrics.

The analysis is educational and exploratory, not a clinical
decision-support tool.


## Running the API with Docker

The project includes a FastAPI application packaged with Docker. The trained XGBoost pipeline is loaded when the application starts.

### Prerequisites

- Docker Desktop installed and running.
- Docker Compose available through Docker Desktop.

### Start the API

From the project root directory, run:

```bash
docker compose up --build
```

This builds the Docker image and starts the API container.

### Access the API

Once the container is running, open:

- **Swagger UI:** http://localhost:8000/docs
- **API root:** http://localhost:8000/

Available endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Check API availability |
| POST | `/predict` | Submit patient information for classification |

### Stop the API

Press `Ctrl + C` in the terminal, then run:

```bash
docker compose down
```

### Run automated tests locally

With the project's Python environment activated and development dependencies installed:

```bash
python -m pytest -v
```