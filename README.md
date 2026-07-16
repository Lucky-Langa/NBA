# 🏀 NBA Defensive Rating & Playoff Success Analysis (1996–2025)

> **Does elite defense win championships?** This project investigates the relationship between NBA team defensive efficiency and postseason success using nearly three decades of data, three statistical methods, and machine learning to predict playoff wins from advanced stats.

![](assets/giphy.gif)
---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Statistical Analysis](#statistical-analysis)
- [Machine Learning](#machine-learning)
- [Key Findings](#key-findings)
- [Project Structure](#project-structure)
- [Installation](#installation)

---

## Project Overview

This analysis answers a core basketball question: **do teams with elite defensive ratings win significantly more playoff games?**

The project uses three complementary statistical methods — a **two-sample Z-test**, a **Poisson probability model**, and a **10,000-iteration bootstrap** — to build converging evidence, then trains a **Random Forest Regressor** to predict playoff wins from a team's advanced statistics profile.

---

## Dataset

The dataset (`nba_machine_learning_dataset.csv`) covers all 30 NBA teams across seasons **1996-97 through 2024-25**, with one row per team-season.

**Key features used:**

| Feature | Description |
|---------|-------------|
| `DEF_RATING` | Points allowed per 100 possessions (lower = better) |
| `OFF_RATING` | Points scored per 100 possessions |
| `NET_RATING` | Offensive minus defensive rating |
| `TS_PCT` | True shooting percentage |
| `EFG_PCT` | Effective field goal percentage |
| `PACE` | Possessions per 48 minutes |
| `PIE` | Player Impact Estimate (team-level) |
| `AST_PCT`, `AST_TO`, `AST_RATIO` | Assist efficiency metrics |
| `OREB_PCT`, `DREB_PCT`, `REB_PCT` | Rebounding percentages |
| `TM_TOV_PCT` | Turnover percentage |
| `PLAYOFF_WINS` | Total playoff wins that season (target variable) |

---

## Exploratory Data Analysis

### Total Playoff Wins by Team (1996–2025)

A historical view of which franchises have accumulated the most playoff wins over the study period.

![Total Playoff Wins by Team](assets/total_playoff_wins_by_teams.png)

---

### Defensive Rating vs Playoff Wins

The scatter plot below shows the core relationship under investigation. Each point is a team-season; the regression line (with 95% CI) shows a clear negative trend — **as defensive rating decreases (improves), playoff wins increase**.

![DEF_RATING vs Playoff Wins](assets/def_rating_Vs_Playoffs_wins.png)

The Pearson correlation confirms a statistically significant negative relationship between `DEF_RATING` and `PLAYOFF_WINS`.

---

### Distributions

**Defensive Rating distribution** across all team-seasons, with mean and ±1 SD marked. The annotation highlights the direction of defensive improvement.

![Distribution of DEF_RATING](assets/distribution_of_team_def_rating.png)

**Playoff wins distribution** is right-skewed — most team-seasons end early, with a small number of teams achieving deep runs.

![Distribution of Playoff Wins](assets/distribution_of_playoff_wins.png)

---

### Elite vs Non-Elite Defense

Teams were classified each season using a **season-relative threshold**: the bottom 25th percentile of `DEF_RATING` within a season = *Elite Defense*. This accounts for the natural evolution of league-wide defensive efficiency over 30 years.

![Playoff Wins by Defensive Group](assets/playoffs_wins_by_defensive_group.png)

The box plot shows a clear separation in playoff win distributions between the two groups. The Mann–Whitney U test confirms this difference is statistically significant.

---

### Elite Defense Threshold Over Time

The 25th percentile `DEF_RATING` threshold fluctuates by season, reflecting rule changes, pace shifts, and eras (note the 1998-99 lockout season and the 2019-20 Bubble year).

![Elite Defense Threshold by Season](assets/elite_defensive_threshold.png)

---

### Feature Correlation Matrix

A Pearson correlation heatmap of all numeric features. Cells outlined in black denote strong correlations (|r| ≥ 0.70). This informs feature selection and reveals multicollinearity before modeling.

![Feature Correlation Matrix](assets/feature_correlation.png)

---

## Statistical Analysis

Three methods were used to test the hypothesis: *elite defensive teams win significantly more playoff games.*

### 1. Two-Sample Z-Test

| | Elite Defense (< 25th pct) | Non-Elite Defense (≥ 25th pct) |
|---|---|---|
| Sample size | 220 | 622 |
| Mean playoff wins | 5.936 | 1.645 |
| Difference (μ₁ − μ₂) | **4.292** | — |
| Z-statistic | **11.582** | — |
| P-value (one-sided) | **< 0.0001** | — |

**Conclusion:** At α = 0.05, we **reject H₀**. Elite defensive teams win an average of **4.29 more playoff games** per season than non-elite teams.

---

### 2. Poisson Probability Model

The probability of achieving a **deep postseason run (≥ 12 wins, i.e. reaching the Conference Finals)** was modelled using each group's mean wins as the Poisson rate parameter (λ).

![Poisson Distribution of Playoff Wins](assets/poisson_distribution.png)

| | Elite Defense | Non-Elite Defense |
|---|---|---|
| λ (mean playoff wins) | 5.936 | 1.645 |
| P(W ≥ 12) | **1.87%** | 0.000018% |
| Likelihood ratio | **~103,568×** more likely | — |

**Conclusion:** Elite defensive teams are over **100,000 times more likely** to reach the Conference Finals than non-elite defensive teams.

---

### 3. Bootstrap Analysis (B = 10,000)

A non-parametric bootstrap confirmed the Z-test result without relying on distributional assumptions.

| Metric | Value |
|---|---|
| Bootstrap iterations | 10,000 |
| Observed mean (λ) | 5.936 |
| 95% CI lower bound | 5.26 |
| 95% CI upper bound | 6.63 |
| Margin of error | ± 0.69 |

**Conclusion:** The 95% CI [5.26, 6.63] lies entirely above the non-elite mean of 1.645 — confirming the group difference is not attributable to sampling variability.

All three methods converge: **elite defensive efficiency is strongly and consistently associated with deeper postseason runs.**

---

## Machine Learning

### Question
> *Given a team's advanced statistics, how many playoff games are they expected to win?*

### Data Split (Temporal)

| Split | Seasons | Purpose |
|---|---|---|
| Training | 1996-97 → 2005-06 | Model fitting |
| Testing | 2006-07 → 2015-16 | Held-out evaluation |
| Validation | 2016-17 → 2024-25 | Generalization check |

Temporal splitting was used (not random) to prevent data leakage across seasons.

### Features

```
OFF_RATING, DEF_RATING, NET_RATING, AST_PCT, AST_TO, AST_RATIO,
OREB_PCT, DREB_PCT, REB_PCT, TM_TOV_PCT, EFG_PCT, TS_PCT, PACE, PIE
```

### Model Comparison

Three baseline models were compared:

| Model | Test R² | Val R² | Overfitting |
|---|---|---|---|
| **Random Forest ✓** | **0.4491** | **0.3799** | Minimal (7%) |
| Linear Regression | 0.4066 | 0.1099 | Severe (37%) |
| Decision Tree | 0.0117 | 0.2114 | Critical |

**Random Forest** was selected as the best model due to:
- Highest test R² (0.4491 — explains ~45% of variance in playoff wins)
- Consistent generalization (only 7% drop to validation)
- Ability to capture nonlinear feature interactions
- Robustness to outliers via ensemble voting

### Hyperparameter Tuning

Both **RandomizedSearchCV** (50 iterations, 5-fold CV) and **GridSearchCV** were applied to optimize the Random Forest. The best parameters were identified by minimizing RMSE.

### Feature Importance

After tuning, `DEF_RATING`, `NET_RATING`, and `PIE` emerged as the most predictive features for playoff wins.

![Feature Importance](assets/feature_importance.png)

### Residual Plot

The residual plot for the best model shows errors scattered around zero with no strong systematic pattern — indicating the model is not systematically over- or under-predicting.

![Residual Plot](assets/RandomSearch_residual_Plot.png)

### Actual vs Predicted

![Actual vs Predicted Playoff Wins](assets/Actual_PlayOffWins_VS_Predicted_PlayOffWins.png)

---

## Key Findings

1. **Elite defense and playoff success are strongly linked.** Teams in the bottom 25th percentile of defensive rating (per season) averaged 4.29 more playoff wins than non-elite defensive teams (Z = 11.582, p < 0.0001).

2. **The effect is massive at the extremes.** Under the Poisson model, elite defensive teams are ~103,568 times more likely to reach the Conference Finals than non-elite defensive teams.

3. **The relationship is stable across eras.** The bootstrap CI [5.26, 6.63] and the consistent seasonal threshold trend confirm this holds across 30 years of NBA basketball.

4. **Random Forest best predicts playoff wins** from advanced stats (Test R² = 0.45, Val R² = 0.38), with `DEF_RATING`, `NET_RATING`, and `PIE` as the top predictors.

> **Note:** Association ≠ causation. Playoff success is shaped by many factors beyond defense, including offensive efficiency, roster depth, health, and schedule. These findings represent strong statistical evidence within the scope of the features analyzed.

---

## Project Structure

```
.
├── data/
│   └── nba_machine_learning_dataset.csv
├── assets/
│   ├── total_playoff_wins_by_teams.png
│   ├── def_rating_Vs_Playoffs_wins.png
│   ├── distribution_of_team_def_rating.png
│   ├── distribution_of_playoff_wins.png
│   ├── playoffs_wins_by_defensive_group.png
│   ├── elite_defensive_threshold.png
│   ├── feature_correlation.png
│   ├── poisson_distribution.png
│   ├── feature_importance.png
│   ├── RandomSearch_residual_Plot.png
│   └── Actual_PlayOffWins_VS_Predicted_PlayOffWins.png
├── DEF_Rating.ipynb
└── README.md
```

---

## Installation

```bash
# Clone the repo
git clone https://github.com/your-username/nba-def-rating-analysis.git
cd nba-def-rating-analysis

# Install dependencies
pip install pandas numpy seaborn matplotlib scipy scikit-learn nba_api

# Launch the notebook
jupyter notebook DEF_Rating.ipynb
```

**Dependencies:** `pandas`, `numpy`, `seaborn`, `matplotlib`, `scipy`, `scikit-learn`, `nba_api`
