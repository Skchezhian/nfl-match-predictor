# NFL Match Winner Predictor

A machine learning system that predicts NFL game winners using historical game data scraped from 300+ matches. Built with Python, deployed on AWS for scalable inference.

---

## Results

| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| Logistic Regression | ~65% | ~0.70 |
| Random Forest | ~63% | ~0.68 |
| Gradient Boosting | ~64% | ~0.69 |

Baseline (always predict home team): ~57%  
Model improvement over baseline: **~8 percentage points**

---

## How it works

### 1. Data Collection (`scrapers/nfl_scraper.py`)
- Scrapes game results and team stats from Pro Football Reference
- Collects 300+ games across 4 NFL seasons (2020–2023)
- Extracts: scores, yards, turnovers, home/away, week, date

### 2. Feature Engineering (`utils/features.py`)
- **Rolling stats** (last 5 games): win rate, points scored/allowed, point differential
- **No data leakage**: each game's features only use games played before it
- **Rest days**: days since each team's last game
- **Head-to-head history**: historical win rate between the two teams
- **Differential features**: home minus away for each stat

### 3. Model Training (`models/train.py`)
- **Walk-forward cross-validation**: trained on past, tested on future (no leakage)
- Primary model: **Logistic Regression** (interpretable, strong baseline)
- Also benchmarks Random Forest and Gradient Boosting
- Evaluation: accuracy, ROC-AUC, Brier score, confusion matrix

### 4. AWS Deployment (`aws/deploy.py`)
- Trained model stored in **S3**
- Inference served via **AWS Lambda** (serverless, scales automatically)
- REST endpoint via API Gateway

---

## Quickstart

```bash
pip install -r requirements.txt

# Scrape data (requires internet; be polite with rate limiting)
python scrapers/nfl_scraper.py --seasons 2020 2021 2022 2023

# Engineer features
python utils/features.py

# Train model
python models/train.py

# Predict a game
python predict.py --home "Kansas City Chiefs" --away "Buffalo Bills"
```

**Demo mode** (no scraping needed — uses synthetic data):
```bash
python models/train.py   # auto-generates synthetic data if real data not found
```

---

## Example prediction

```
$ python predict.py --home "Kansas City Chiefs" --away "Buffalo Bills"

=============================================
  NFL GAME PREDICTION
=============================================
  Kansas City Chiefs (Home)  vs  Buffalo Bills (Away)
  Predicted Winner:  Kansas City Chiefs
  Home Win Prob:     61.2%
  Away Win Prob:     38.8%
  Model Confidence:  61.2%
=============================================
```

---

## AWS Architecture

```
Client
  ↓ POST /predict {"home_team": "...", "away_team": "..."}
API Gateway
  ↓
Lambda Function (python3.11, 512MB)
  ↓ loads model on cold start
S3 Bucket
  ├── artifacts/logistic_regression.pkl
  ├── artifacts/feature_cols.pkl
  └── data/nfl_features.csv
```

Deploy to AWS:
```bash
# Upload model to S3 + deploy Lambda
python aws/deploy.py --bucket my-nfl-predictor --region us-east-1 --role-arn arn:aws:iam::123456:role/lambda-role
```

---

## Project structure

```
nfl-match-predictor/
├── predict.py                  # Prediction CLI
├── scrapers/
│   └── nfl_scraper.py          # Pro Football Reference scraper
├── utils/
│   ├── features.py             # Rolling feature engineering
│   └── synthetic.py            # Synthetic data for demo/testing
├── models/
│   └── train.py                # Training, CV, evaluation, plots
├── aws/
│   └── deploy.py               # S3 + Lambda deployment
├── data/
│   ├── raw/                    # Scraped CSVs
│   └── processed/              # Engineered features
├── outputs/                    # Evaluation plots
└── requirements.txt
```

---

## Key design decisions

**Why Logistic Regression as primary model?**  
NFL prediction is notoriously noisy (~60-65% ceiling for most models). Logistic Regression is interpretable — you can explain to a stakeholder *why* a team is favored (coefficient on point differential, rest advantage, etc). Complex models like GBMs don't meaningfully outperform it here.

**Why walk-forward CV?**  
Standard k-fold CV would train on Week 15 data to predict Week 3 games — that's impossible in practice. Walk-forward CV ensures every prediction is made with only historically available information, giving a realistic accuracy estimate.

**Why rolling stats over season averages?**  
A team's Week 1 stats are irrelevant to a Week 15 prediction. Rolling 5-game windows capture current form, which is more predictive.
