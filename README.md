<div align="center">

# A Structurally Sparse and Robust XAI Framework

**Credit scoring that explains itself: the model's coefficients *are* the explanation.**

[![Journal](https://img.shields.io/badge/AI%20and%20Ethics-Springer%20Nature-c65102)](https://link.springer.com/article/10.1007/s43681-026-01322-w)
[![DOI](https://img.shields.io/badge/DOI-10.1007%2Fs43681--026--01322--w-1f6feb)](https://doi.org/10.1007/s43681-026-01322-w)
![Published](https://img.shields.io/badge/Published-26%20August%202026-2ea44f)
![Topic](https://img.shields.io/badge/Topic-Explainable%20AI-6f42c1)

**[Read the paper on Springer](https://link.springer.com/article/10.1007/s43681-026-01322-w)** · [Method](#proposed-method) · [Results](#results) · [Cite](#citation)

</div>

---

## Why this work

Credit decisions affect people directly, and rules such as the GDPR and the EU AI Act raise the bar for explaining them. Ensemble models predict well but are opaque, and post-hoc explainers only approximate what they do.

This paper takes the **ante-hoc** route. The predictor is a sparse logistic regression (**SparseLR**), so there is no second model explaining the first.

## Highlights

- **Interpretable by design.** An L1 penalty drives irrelevant weights to zero, leaving a compact coefficient vector that can be read directly.
- **Domain-aware features.** A feature engineering module, Φ(·), turns raw transactional signals into quantities a person can understand.
- **Competitive accuracy.** On German Credit, SparseLR reaches a mean AUC of **0.783**, on par with Random Forest at 0.782.
- **Stress-tested.** The framework is audited under stochastic noise, missing-data masking and bounded random perturbations.

## Proposed method

<p align="center">
  <img src="assets/proposed-method.jpg" alt="Flowchart of the proposed framework, from raw data through feature engineering, data division and SparseLR training to robustness validation" width="100%">
</p>

| Stage | What happens |
|:--|:--|
| **1. Feature engineering, Φ(·)** | Utilization ratios, payment trends, bill volatility and demographic discretization form an enriched feature space |
| **2. Data division** | The data is split into training, validation and test sets |
| **3. SparseLR formulation** | Sparse logistic regression with L1 regularization and class balancing |
| **4. Training** | Z-score normalization, outlier clipping, hyperparameter tuning, coordinate descent, convergence check, deterministic seeding |
| **5. Robustness validation** | Gaussian perturbation, missing data and gradient-free perturbations feed a composite robustness score |

The core is L1-penalised logistic regression, shown here in its standard form:

$$
\min_{w,\,b}\; \frac{1}{n}\sum_{i=1}^{n}\log\left(1+e^{-y_i\left(w^\top \Phi(x_i)+b\right)}\right)+\lambda\lVert w\rVert_1
$$

A larger λ sets more weights to exactly zero, which gives a shorter explanation.

## Results

<p align="center">
  <img src="assets/auc-comparison.png" alt="Dot plot of mean AUC for SparseLR and baseline models on German Credit and Taiwan" width="85%">
</p>

Mean AUC as reported in the paper's abstract:

| Model | German Credit | Taiwan Default of Credit Card Clients |
|:--|:--:|:--:|
| **SparseLR (proposed)** | **0.783** | 0.744 |
| Random Forest | 0.782 | 0.785 |
| Gradient Boosting | 0.772 | **0.787** |
| Decision Tree | – | 0.770 |

Bold marks the best value in each column. A dash means the abstract gives no value.

- **German Credit:** SparseLR is on par with the ensembles.
- **Taiwan:** full transparency costs 0.043 AUC against Gradient Boosting, the strongest baseline.

### What "robust" means here

The tests cover **random and stress-based** perturbations, under which SparseLR kept more stable decision boundaries than the opaque baselines. They do not measure resistance to gradient-based or other optimisation-driven adversarial attacks.

## Datasets

| Dataset | Setting | Source |
|:--|:--|:--|
| German Credit | Cross-sectional | [UCI](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) |
| Australian Credit | Credit approval | [UCI](https://archive.ics.uci.edu/dataset/143/statlog+australian+credit+approval) |
| Default of Credit Card Clients (Taiwan) | Transactional, revolving credit | [UCI](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) |

## Authors

| Author | Affiliation |
|:--|:--|
| **Deniz NoorMohammadzadehMaleki** ([@Deniznmm](https://github.com/Deniznmm)) | Department of Computer Engineering, NT.C., Islamic Azad University, Tehran, Iran |
| **Mahdi Baghaei Oskouei** | Faculty of Electrical and Computer Engineering, University of Tabriz, Tabriz, Iran |
| **Alireza Taheri** | Department of Computer Engineering, SR.C, Islamic Azad University, Tehran, Iran |
| **Amirfarhad Farhadi** | School of Computer Engineering, Iran University of Science and Technology, Tehran, Iran |
| **Azadeh Zamanifar** (corresponding author) | Department of Computer Engineering, SR.C, Islamic Azad University, Tehran, Iran |

## Citation

```bibtex
@article{noormohammadzadehmaleki2026sparse,
  title   = {A structurally sparse and robust {XAI} framework},
  author  = {NoorMohammadzadehMaleki, Deniz and Baghaei Oskouei, Mahdi and Taheri, Alireza and Farhadi, Amirfarhad and Zamanifar, Azadeh},
  journal = {AI and Ethics},
  volume  = {6},
  number  = {5},
  pages   = {481},
  year    = {2026},
  doi     = {10.1007/s43681-026-01322-w}
}
```

## Full paper

The article is available on the publisher's site:
**[link.springer.com/article/10.1007/s43681-026-01322-w](https://link.springer.com/article/10.1007/s43681-026-01322-w)**

© The Author(s), under exclusive licence to Springer Nature Switzerland AG.
