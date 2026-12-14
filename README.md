# LA Traffic Congestion Clustering

Unsupervised machine learning project conducted at the **University of California, Riverside**. We cluster Los Angeles traffic volume data to find groups of congestion patterns and compare three clustering approaches, including a neural-network method.

**Team**: Ethan Chin, David Viramontes, Nima Vosuqi

## Overview

The dataset has 5,350 rows of traffic records with volume, road type, month, year, orientation, and day of week. We compare how well different models separate the data, tune their key hyperparameters, test the effect of dimensionality reduction, and use hypothesis testing to decide which features to drop.

## Models

| Model | Type | Tuned parameters |
|---|---|---|
| K-Means++ | Centroid-based clustering | Number of clusters *k* (2 to 9) |
| DBSCAN | Density-based clustering | `eps`, with `min_samples = 10` |
| Autoencoder + K-Means++ | Neural network (TensorFlow/Keras) | Learning rate (0.01, 0.001, 0.0001), *k* |

The autoencoder compresses the features to a 2-D code, and K-Means++ then clusters that code.

## Methods

- **Preprocessing:** log-transformed volume, one-hot encoded road type, weekend flag, and standardized features.
- **Evaluation metrics:** Silhouette score, Calinski-Harabasz score, and Davies-Bouldin score. DBSCAN scores are computed without noise points, and the noise count is reported with them.
- **Dimensionality reduction:** PCA to 2 components (about 33% of the variance), with model performance compared before and after.
- **Hypothesis testing:** chi-square tests of independence between each feature and volume level (Low, Medium, High terciles), with Bonferroni correction and Cramér's V as the effect size.

## Key Findings

- Road type is the only feature with a clear relationship to traffic volume (Cramér's V = 0.279). Weekend had the smallest effect, so it was removed.
- Removing the weekend feature improved all three models on all three metrics.
- The best model was **DBSCAN (eps = 0.5, min_samples = 10) on the reduced features**: silhouette 0.724, Calinski-Harabasz 7,625, Davies-Bouldin 0.383, with 7 clusters and 6 noise points.
- K-Means++ was the weakest model on the standardized features (silhouette 0.392 after feature removal).
- Higher scores after PCA and feature removal partly reflect a simpler feature space. We treat them as evidence of cluster separation, not proof of meaningful congestion groups.

Note: the early K-Means++ and DBSCAN tuning uses the unscaled 2-feature data (Total Volume, Index), while PCA and hypothesis testing use 9 standardized features, so scores are not directly comparable across those sections.

## Repository Contents

- `Machine Learning.ipynb`: main notebook with preprocessing, tuning, PCA, and hypothesis testing
- `[data file name]`: traffic dataset
- `Phase_5_Report.pdf`: final report
- `[slides file name].pdf`: presentation slides

## Getting Started

```bash
git clone https://github.com/[username]/[EE016-Traffic-Clustering].git
cd [EE016-Traffic-Clustering]
pip install numpy pandas matplotlib scikit-learn scipy tensorflow
jupyter notebook "Machine Learning.ipynb"
```

## Tech Stack

Python, pandas, NumPy, scikit-learn, TensorFlow/Keras, SciPy, Matplotlib

## Data Source

[EE16_LA county traffic volume data]: https://colab.research.google.com/drive/12BsPkoVZ9Asogc7Yf--H7yUwtfAuiP3X?usp=sharing
