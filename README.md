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

