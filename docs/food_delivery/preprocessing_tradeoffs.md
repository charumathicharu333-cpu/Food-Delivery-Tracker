\# Day 18 – Preprocessing Trade-offs



\## Project: Food Delivery Tracker



\### 1. Missing Value Handling

\- Numerical columns use median imputation.

\- Categorical columns use mode imputation.

\- Advantage: Keeps useful records instead of deleting rows.

\- Trade-off: Imputed values may not represent the original values.



\### 2. Outlier Handling

\- Used IQR-based clipping.

\- Advantage: Reduces the impact of extreme values.

\- Trade-off: Some genuine extreme delivery values may be reduced.



\### 3. Categorical Encoding

\- Used One-Hot Encoding.

\- Advantage: Converts categorical values into numerical features.

\- Trade-off: Creates additional columns and increases dataset size.



\### 4. Feature Scaling

\- Used StandardScaler.

\- Advantage: Helps numerical features use a comparable scale.

\- Trade-off: Standardized values are less directly interpretable.



\### 5. Train/Test Split

\- Used 80% training and 20% testing.

\- Advantage: Provides separate data for model evaluation.

\- Trade-off: A smaller test set may not represent every possible case.



\### 6. Performance

\- Dataset size: 30,000 records.

\- Processing time: 0.288853 seconds in the latest run.

\- Throughput: 103,859.16 records per second.



\### 7. Conclusion

The selected preprocessing methods provide a balance between data quality, processing speed, and machine learning readiness.

