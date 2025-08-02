# Hotel Booking Prediction using LambdaRank

A machine learning project that applies predictive analytics to hotel booking behaviors using ranking algorithms to optimize hotel search results.

## Project Overview

This project implements a hotel booking prediction system that ranks hotels based on the likelihood of being booked. Using data from an 8-month period (November 2012 - June 2013) containing ~5 million search-property combinations, the system employs LambdaRank algorithm to optimize hotel rankings for improved booking rates.

## Dataset

- **Size**: ~5 million instances across train/test sets
- **Features**: 50-54 attributes per query-property combination
- **Time Period**: November 2012 - June 2013
- **Target**: Predict optimal hotel ranking based on booking likelihood

## Key Features

### Engineered Features
- **Count Window**: Booking demand and urgency indicator
- **Unexplained Price (UMP)**: Price deviation from historical trends
- **Price Difference**: Visitor's historical rate vs current price
- **Star Rating Difference**: Visitor preferences vs property rating
- **Location Score Ratio**: Location attribute importance
- **Per Capita Fee**: Property affordability per occupant
- **Total Fee**: Overall expense estimate

### Core Attributes
- Property review scores and location metrics
- Price in USD and origin-destination distance
- Search parameters (adults, children, rooms, length of stay)

## Methodology

### Algorithm: LambdaRank
- Directly optimizes NDCG@5 ranking metric
- Uses pairwise comparisons for weight updates
- Handles large datasets efficiently
- Focuses on ranking rather than absolute predictions

### Model: LGBMRanker
- **Validation Score**: 0.38189
- **Objective**: lambdarank
- **Metric**: NDCG@5
- **Key Parameters**: 100 leaves, 0.012 learning rate, 5000 rounds

### Data Processing
- Missing value imputation using first quartile by country
- Feature engineering with pricing and location dynamics
- Label optimization (booked samples weighted as 30 vs 5)

## Results

- **Final NDCG@5 Score**: 0.38189 on validation set
- **Significant improvement** from baseline KNN (0.22667)
- **Feature engineering** provided the largest performance gains

## Project Structure

```
├── DMT_A2.pdf                          # Project report
├── analysis.py                         # Data analysis scripts
├── data/                              # Dataset files
├── models/                            # Trained model files
├── process_data.py                    # Data preprocessing
├── train.py                           # Model training
├── model.py                           # Model definitions
└── submissions/                       # Kaggle submission files
```

