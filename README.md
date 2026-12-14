\# Food Delivery Tracker



\## Project Overview



Food Delivery Tracker is a Python-based data processing

project that generates, validates, cleans and analyses

food delivery records using Pandas and NumPy.



\## Project Features



\- Generates 25,000 food delivery records.

\- Uses Conda virtual environment.

\- Supports JupyterLab analysis.

\- Handles missing values.

\- Removes duplicate order IDs.

\- Performs data validation.

\- Measures execution time and memory usage.

\- Generates JSON performance reports.

\- Includes automated unit tests.

\- Includes GitHub Actions CI.

\- Includes Bandit security scanning.



\## Technologies



\- Python 3.11

\- Conda

\- Pandas

\- NumPy

\- JupyterLab

\- Matplotlib

\- Pytest

\- PSUtil

\- Bandit

\- GitHub Actions



\## Dataset



The generated dataset contains:



\- Order ID

\- Customer ID

\- Restaurant

\- City

\- Delivery Partner

\- Order Amount

\- Delivery Time

\- Rating

\- Order Status

\- Order Date



\## Performance Results



Dataset size: 25,000 records



Initial generation:

\- Execution time: 0.1153 seconds

\- Throughput: 216,769.08 records/second



Data cleaning:

\- Execution time: 0.112017 seconds

\- Throughput: 223,181.01 records/second

\- Missing values before: 1,000

\- Missing values after: 0

\- Memory increase: 7.66 MB



Results are machine-dependent.



\## Setup



Create the Conda environment:



&#x20;   conda create -p E:\\conda-envs\\food-delivery-day17 python=3.11 -y



Activate:



&#x20;   conda activate E:\\conda-envs\\food-delivery-day17



Install dependencies:



&#x20;   pip install pandas numpy jupyterlab pytest psutil matplotlib bandit



\## Run Project



&#x20;   run\_project.bat



\## Run Tests



&#x20;   python -m pytest tests/food\_delivery -v



\## Start JupyterLab



&#x20;   jupyter lab



\## Security Check



&#x20;   bandit -r src/food\_delivery



\## Output Files



\- data/food\_delivery/orders.csv

\- data/food\_delivery/cleaned\_orders.csv

\- reports/food\_delivery/pipeline\_report.json



\## Project Status



Day 17 - Food Delivery Tracker



\## Day 18 – Pandas Data Pre-processing



\### Objective

Implemented a Pandas-based preprocessing pipeline for the Food Delivery Tracker, capable of handling 30,000 records.



\### Features

\- Generated and processed 30,000 records.

\- Handled missing numerical and categorical values.

\- Applied IQR-based outlier clipping.

\- Performed One-Hot Encoding.

\- Applied StandardScaler.

\- Split data into training and testing datasets.

\- Added input validation and edge-case tests.

\- Generated a JSON performance report.



\### Results



| Metric | Result |

|---|---:|

| Total records | 30,000 |

| Training records | 24,000 |

| Testing records | 6,000 |

| Missing values before | 1,200 |

| Missing values after | 0 |

| Encoded features | 30 |

| Latest runtime | 0.288853 seconds |

| Throughput | 103,859.16 records/second |

| Day 18 tests | 15 passed |



\### Generated Files

\- `data/food\_delivery/train.csv`

\- `data/food\_delivery/test.csv`

\- `reports/food\_delivery/preprocessing\_report.json`

\- `src/food\_delivery/day18\_preprocessing.py`

\- `tests/food\_delivery/test\_preprocessing.py`

\- `run\_preprocessing.bat`



\### Documentation

\- `docs/food\_delivery/preprocessing\_design.md`

\- `docs/food\_delivery/preprocessing\_tradeoffs.md`



\### Run the Pipeline



```bash

python -m src.food\_delivery.day18\_preprocessing

```



Or run:



```bash

run\_preprocessing.bat

```




## Day 18 - Task 2: Exploratory Data Visualizations

### Objective
Analyze the Food Delivery Tracker dataset using Python, Pandas, Matplotlib, and Seaborn.

### Features
- Processes 30,000 food delivery records.
- Generates a scatter plot for delivery time and order amount.
- Generates a correlation heatmap for numeric columns.
- Generates distribution plots with histograms and KDE curves.
- Handles missing numeric values using median imputation.
- Saves visualization images and a JSON performance report.
- Includes input validation and automated tests.

### Output Files
- `01_scatter_plot.png`
- `02_correlation_heatmap.png`
- `03_order_amount_distribution.png`
- `04_delivery_time_minutes_distribution.png`
- `visualization_report.json`

### Performance Results
- Records processed: 30,000
- Charts generated: 4
- Processing time: 4.227412 seconds
- Processing speed: 7,096.54 records/second
- Peak traced memory: 13.685 MB
- DataFrame memory: 10.88 MB

### Run the Project
```bash
run_day18_visualization.bat
```

### Run Tests
```bash
python -m pytest tests/food_delivery -v
```

### Test Results
60 tests passed successfully.





## Day 19 - Scikit-Learn Linear Regression

### Objective
Build a machine learning regression model to predict food delivery order amounts using Scikit-Learn.

### Dataset
- Total records: 35,000
- Training records: 28,000
- Testing records: 7,000
- Target variable: `order_amount`
- Numeric features: `delivery_time_minutes`, `rating`
- Categorical features: `restaurant`, `city`, `delivery_partner`, `order_status`

### Machine Learning Workflow
1. Load cleaned food delivery data.
2. Validate input data and required columns.
3. Split data into training and testing sets (80:20).
4. Impute missing numeric and categorical values.
5. Scale numeric features using StandardScaler.
6. Encode categorical features using OneHotEncoder.
7. Train a Linear Regression model.
8. Evaluate model performance.
9. Save the trained model using Joblib.
10. Generate a JSON performance report.

### Model Evaluation

| Metric | Result |
|---|---:|
| Mean Squared Error (MSE) | 301978.9338 |
| Root Mean Squared Error (RMSE) | ₹549.5261 |
| Mean Absolute Error (MAE) | ₹476.4615 |
| R² Score | -0.0010 |

**Note:** The R² score is approximately zero because the generated target variable has little relationship with the selected input features. The model currently has limited predictive power. This result is reported honestly without artificially changing the score.

### Performance Benchmark

| Metric | Result |
|---|---:|
| Model fitting time | 0.3820 seconds |
| Prediction time | 0.0279 seconds |
| Total execution time | 0.8838 seconds |
| Processing throughput | 39,601 records/second |
| Peak traced memory | 17.47 MB |

### Generated Outputs
- `models/food_delivery/linear_regression.joblib`
- `reports/food_delivery/regression_report.json`
- `data/food_delivery/cleaned_orders.csv`

### Run Day 19

Activate the project environment and execute:

```cmd
run_day19.bat
```

### Run Tests

```cmd
set PYTHONPATH=.
pytest tests/food_delivery -v
```

**Test Result:** 68 passed.

### Technologies
- Python 3.11
- Pandas
- NumPy
- Scikit-Learn
- Joblib
- Pytest


---

# Day 19 - Task 2: Sentiment Classification

## Overview

Implemented a sentiment classification system for the
Food Delivery Tracker using Machine Learning.

The model uses:
- TF-IDF for text feature extraction.
- Linear Support Vector Machine (LinearSVC).
- Three sentiment classes:
  - Positive
  - Neutral
  - Negative

## Dataset

- Total records: 35,000
- Training records: 28,000
- Testing records: 7,000
- Train/test split: 80:20
- Random state: 42

Note: Review text is synthetically generated from delivery
information. Sentiment labels are derived from ratings.
These are not real customer reviews.

## Performance Results

| Metric | Result |
|---|---:|
| Records processed | 35,000 |
| Accuracy | 100% |
| Training and evaluation time | 2.031286 seconds |
| Total pipeline time | 2.604374 seconds |
| Processing speed | 13,438.93 records/second |
| Automated tests | 16 passed |

The accuracy reflects the synthetic dataset design and
does not represent real-world customer sentiment accuracy.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF
- LinearSVC
- Joblib
- Pytest

## Generated Outputs

- models/sentiment_model.joblib
- reports/food_delivery/sentiment_report.json

## Execution

Run the complete workflow:

```bash
run_day19_task2.bat
```

Run tests separately:

```bash
python -m pytest tests/food_delivery/test_sentiment.py -v
```

## Design Decisions and Trade-offs

1. LinearSVC was selected for efficient classification
   with sparse TF-IDF features.
2. TF-IDF converts text into numerical features.
3. Configuration is maintained outside Python code.
4. Stratified splitting maintains class proportions.
5. Synthetic reviews provide reproducible testing.
6. Real customer reviews are required for reliable
   real-world performance evaluation.

## Security and Reliability

- Input column validation.
- Rating range validation.
- Duplicate order ID detection.
- Missing-value checks.
- Configuration validation.
- Automated edge-case tests.
- Model artifacts are generated locally.


## Day 20 - PyTorch Multilayer Perceptron (MLP)

### Project Overview
Implemented a lightweight PyTorch Multilayer Perceptron (MLP) for handwritten digit classification using the MNIST dataset.

The model demonstrates neural network training, validation, testing, performance measurement, and model persistence.

### Dataset
- Dataset: MNIST
- Training records: 40,000
- Validation records: 8,000
- Test records: 10,000
- Input dimensions: 28 × 28 pixels
- Number of classes: 10 (digits 0–9)

### Model Architecture
- Input layer: 784 neurons
- Hidden layer 1: 128 neurons
- Hidden layer 2: 64 neurons
- Output layer: 10 neurons
- Activation: ReLU
- Optimizer: Adam
- Loss function: CrossEntropyLoss
- Learning rate: 0.001
- Batch size: 128
- Epochs: 5
- Total parameters: 109,386

### Training Results

| Epoch | Training Accuracy | Validation Accuracy |
|---|---:|---:|
| 1 | 86.39% | 92.25% |
| 2 | 93.81% | 94.21% |
| 3 | 95.36% | 95.17% |
| 4 | 96.32% | 95.44% |
| 5 | 97.06% | 96.35% |

### Final Evaluation
- Test accuracy: 96.57%
- Test loss: 0.1151
- Macro F1-score: 96.55%
- Total runtime: 38.65 seconds
- Training throughput: 5,407 records/second
- Device: CPU

### Testing
- Total project tests: 97
- Passed: 97
- Failed: 0

### Generated Artifacts
- Model: `models/food_delivery/mnist_mlp.pth`
- Evaluation report: `reports/food_delivery/mlp_report.json`
- Configuration: `config/food_delivery/mlp_settings.json`

### How to Run

```bash
python -m src.food_delivery.mlp
```

### How to Run Tests

```bash
python -m pytest -v
```

### Technical Notes
- Model settings are stored in an external JSON configuration file.
- Random seed is configured for reproducibility.
- Training and evaluation use separate datasets.
- The trained model is saved for later inference.
- Evaluation includes precision, recall, F1-score, and confusion matrix.

### Limitations
This MLP is a digit-classification demonstration using MNIST. It is not a production food-delivery prediction model.
