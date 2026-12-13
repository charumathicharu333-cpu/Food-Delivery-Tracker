\# Day 18 – Pandas Data Pre-processing Design



\## Project: Food Delivery Tracker



\### 1. Objective

Build a Pandas-based preprocessing pipeline capable of handling 30,000 food delivery records.



\### 2. Data Cleaning

\- Identify and handle missing values.

\- Use median imputation for numerical columns.

\- Use mode imputation for categorical columns.

\- Validate input data and reject invalid records.



\### 3. Outlier Handling

\- Apply the Interquartile Range (IQR) method.

\- Clip numerical outliers using training data boundaries.



\### 4. Categorical Encoding

\- Apply One-Hot Encoding to categorical features.

\- Keep training and testing feature columns consistent.



\### 5. Data Splitting

\- Training dataset: 80% (24,000 records).

\- Testing dataset: 20% (6,000 records).



\### 6. Feature Scaling

\- Apply StandardScaler.

\- Fit the scaler on training data and transform testing data.



\### 7. Performance

\- Records processed: 30,000.

\- Missing values before cleaning: 1,200.

\- Missing values after cleaning: 0.

\- Encoded features: 30.

\- Latest processing time: 0.288853 seconds.



\### 8. Output Files

\- data/food\_delivery/train.csv

\- data/food\_delivery/test.csv

\- reports/food\_delivery/preprocessing\_report.json



\### 9. Conclusion

The preprocessing pipeline successfully cleans, transforms, and splits 30,000 food delivery records for future machine learning tasks.

