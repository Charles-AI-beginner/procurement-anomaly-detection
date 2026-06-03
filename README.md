# AuditSight

Procurement anomaly detection system that identifies potentially suspicious public procurement contracts using machine learning and interactive risk analytics.

## Live Demo

Streamlit App: [https://your-app-url.streamlit.app](https://procurement-anomaly-detection-4gugap6vqsprllhq9dr5tc.streamlit.app/)

## Overview

AuditSight analyzes procurement contracts and assigns a risk score using a combination of:

- Logistic Regression (risk scoring)
- Isolation Forest (anomaly detection)
- Feature engineering on buyer, supplier, pricing, and temporal patterns

The system ranks contracts based on risk and provides explanations through an interactive dashboard.


## Features

- Contract risk scoring
- Anomaly detection
- Supplier concentration analysis
- Buyer spending analysis
- Interactive filtering
- Contract-level explanations

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib

  ## Screenshots

![Dashboard](assets/image.png)
![Ranked Risk List](assets/RiskRank.png)
![Supplier Win Ratio](assets/SupplierWinRatio.png)
![RiskScore Distribution](assets/RiskScore.png)
![Contract Details](assets/ContractDetails.png)
