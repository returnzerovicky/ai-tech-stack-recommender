# 🤖 AI Tech Stack Recommendation System

A content-based recommendation system that suggests suitable technology careers based on user skills using **TF-IDF Vectorization** and **Cosine Similarity**.

## Features

- Accepts user skills as input
- Converts skills into TF-IDF vectors
- Computes similarity using Cosine Similarity
- Ranks job roles
- Displays Top 3 recommendations

## Tech Stack

- Python
- Pandas
- Scikit-learn
- TF-IDF
- Cosine Similarity

## Run

```bash
pip install -r requirements.txt
python recommender.py
```

## Example Input

```
python machine learning sql
```

## Example Output

```
1. Machine Learning Engineer
2. Data Scientist
3. Backend Developer
```