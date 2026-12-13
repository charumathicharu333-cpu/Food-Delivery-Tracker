\# NumPy Trade-offs Report – Day 17



\## Advantages



\- Vectorized operations reduce Python-level loops.

\- Matrix multiplication supports efficient numerical transformations.

\- Dot products simplify weighted scoring.

\- Multidimensional arrays support grouped analysis.

\- NumPy provides high processing throughput.



\## Trade-offs



| Approach | Advantage | Limitation |

|---|---|---|

| NumPy vectorization | Fast calculations | Uses memory for arrays |

| Pandas | Easy tabular data handling | Additional processing overhead |

| Matrix multiplication | Efficient transformations | Requires compatible dimensions |

| 3D arrays | Grouped numerical analysis | Requires careful reshaping |

| Strict validation | Protects data quality | Rejects incomplete raw records |



\## Design Decision



Pandas is used for CSV input and output. NumPy is used for numerical calculations.



The cleaned dataset is used to preserve all 25,000 records while ensuring numerical calculations receive valid values.



\## Future Improvements



\- Compare NumPy with Pandas performance.

\- Add memory usage measurements.

\- Support configurable grouping.

\- Add more delivery performance metrics.

\- Benchmark larger datasets.

