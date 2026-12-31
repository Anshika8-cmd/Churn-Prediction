# Churn-Prediction

# Customer Churn Prediction

A web app that predicts whether a telecom customer is likely to leave, using Logistic Regression and Flask.

## Features
- Data cleaning, feature scaling and one-hot encoding in one Scikit-learn pipeline
- Web form that shows the prediction and probability

## Tech Stack
Python, Pandas, Scikit-learn, Flask, HTML, CSS, JavaScript

## Results (20% test split)
| Metric | Score |
|---|---|
| Accuracy | 78.7% |
| Recall | 51.6% |
| ROC-AUC | 0.83 |

Always predicting "stays" would give 73.4% accuracy.

## Run Locally
```
pip install flask pandas scikit-learn==1.7.2 joblib
python app.py
```
Open http://127.0.0.1:5000

To retrain: `python train_model.py`

## Limitations
The form collects 8 inputs. The other 11 use fixed default values.

