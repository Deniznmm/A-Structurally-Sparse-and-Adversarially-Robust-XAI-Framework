<div align="center">

# A Structurally Sparse and Robust XAI Framework

**Credit scoring that explains itself: the model's coefficients *are* the explanation.**

[![Journal](https://img.shields.io/badge/AI%20and%20Ethics-Springer%20Nature-c65102)](https://link.springer.com/article/10.1007/s43681-026-01322-w)
[![DOI](https://img.shields.io/badge/DOI-10.1007%2Fs43681--026--01322--w-1f6feb)](https://doi.org/10.1007/s43681-026-01322-w)
![Published](https://img.shields.io/badge/Published-26%20August%202026-2ea44f)
![Topic](https://img.shields.io/badge/Topic-Explainable%20AI-6f42c1)
![Language](https://img.shields.io/badge/Language-Python-3776AB?logo=python&logoColor=white)

**[Read the paper on Springer](https://link.springer.com/article/10.1007/s43681-026-01322-w)** · [Method](#proposed-method) · [Results](#results) · [Explanation](#the-explanation-learned-coefficients) · [Robustness](#robustness) · [Cite](#citation)

</div>

---

## Why this work

Credit decisions affect people directly, and rules such as the GDPR and the EU AI Act raise the bar for explaining them. Ensemble models predict well but are opaque, and post-hoc explainers only approximate what they do.

This paper takes the **ante-hoc** route. The predictor is a sparse logistic regression (**SparseLR**), so there is no second model explaining the first.

## Highlights

- **Interpretable by design.** An L1 penalty drives irrelevant weights to zero, and the remaining coefficients can be read directly.
- **Domain-aware features.** A feature engineering module, Φ(·), turns raw transactional signals into quantities a person can understand.
- **Competitive accuracy.** Mean AUC of **0.783** on German Credit, **0.914** on Australian Credit and **0.744** on Taiwan, within 0.045 of the best black-box model on every dataset.
- **Stress-tested.** Audited under Gaussian noise, missing features and bounded random perturbations, with clear gains on two of the three datasets.

## Proposed method

<p align="center">
  <img src="assets/proposed-method.jpg" alt="Flowchart of the proposed framework, from raw data through feature engineering, data division and SparseLR training to robustness validation" width="100%">
</p>

| Stage | What happens |
|:--|:--|
| **1. Feature engineering, Φ(·)** | Utilization ratios, payment trends, bill volatility and demographic discretization form an enriched feature space |
| **2. Data division** | Stratified 5-fold cross-validation, with transformations fitted on the training fold only |
| **3. SparseLR formulation** | Sparse logistic regression with L1 regularization and class balancing |
| **4. Training** | Z-score normalization, outlier clipping, hyperparameter tuning, coordinate descent, convergence check, deterministic seeding |
| **5. Robustness validation** | Gaussian perturbation, missing data and gradient-free perturbations feed a composite robustness score |

The core minimises a class-balanced log-loss with an L1 penalty:

$$
\mathcal{L}(w,b) = -\sum_{i=1}^{N}\alpha_{y_i}\Big[y_i\log\sigma(w^\top x_i+b)+(1-y_i)\log\big(1-\sigma(w^\top x_i+b)\big)\Big]+\lambda\lVert w\rVert_1
$$

Here α balances the classes, and a larger λ sets more weights to exactly zero.

The feature engineering module Φ(·) is applied to the Taiwan dataset only. German and Australian Credit use their original features.

## Results

All scores come from stratified 5-fold cross-validation, with hyperparameters tuned by a nested grid search.

<p align="center">
  <img src="assets/auc-comparison.png" alt="Mean AUC and standard deviation of five models on German, Australian and Taiwan credit data" width="90%">
</p>

| Model | Type | German | Australian | Taiwan |
|:--|:--|:--:|:--:|:--:|
| **SparseLR (proposed)** | Ante-hoc | **0.7834** | 0.9137 | 0.7436 |
| Standard LR | Ante-hoc | 0.7809 | 0.9106 | 0.7435 |
| Decision Tree | Ante-hoc | 0.7245 | 0.9118 | 0.7697 |
| Gradient Boosting | Black-box | 0.7716 | 0.9298 | **0.7870** |
| Random Forest | Black-box | 0.7825 | **0.9329** | 0.7847 |

Bold marks the best AUC in each column.

- **German Credit:** SparseLR has the highest mean AUC, level with Random Forest within fold variation.
- **Australian Credit:** SparseLR trails Random Forest by 0.019 AUC.
- **Taiwan:** SparseLR trails Gradient Boosting by 0.043 AUC, the largest gap of the three.

<details>
<summary><b>German Credit: all metrics</b></summary>

| Model | Type | AUC | Accuracy | F1 | Precision | Recall | PR-AUC |
|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| SparseLR | Ante-hoc | **0.7834** ± 0.0224 | 0.709 ± 0.0252 | **0.6065** | 0.5115 | **0.7467** | 0.5930 ± 0.0345 |
| Standard LR | Ante-hoc | 0.7809 ± 0.0216 | 0.719 ± 0.0254 | 0.6057 | 0.5236 | 0.7200 | 0.5994 ± 0.0270 |
| Decision Tree | Ante-hoc | 0.7245 ± 0.0339 | 0.645 ± 0.0130 | 0.5354 | 0.4399 | 0.6867 | 0.5001 ± 0.0386 |
| Gradient Boosting | Black-box | 0.7716 ± 0.0280 | **0.754** ± 0.0150 | 0.5191 | **0.6282** | 0.4433 | 0.5910 ± 0.0492 |
| Random Forest | Black-box | 0.7825 ± 0.0326 | 0.739 ± 0.0213 | 0.5454 | 0.5707 | 0.5233 | **0.6201** ± 0.0324 |

</details>

<details>
<summary><b>Australian Credit: all metrics</b></summary>

| Model | Type | AUC | Accuracy | F1 | Precision | Recall | PR-AUC |
|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| SparseLR | Ante-hoc | 0.9137 ± 0.0275 | 0.8507 ± 0.0357 | 0.8471 | 0.7793 | **0.9285** | 0.8858 ± 0.0330 |
| Standard LR | Ante-hoc | 0.9106 ± 0.0262 | 0.8507 ± 0.0382 | 0.8310 | 0.8405 | 0.8241 | 0.8902 ± 0.0241 |
| Decision Tree | Ante-hoc | 0.9118 ± 0.0300 | 0.8522 ± 0.0332 | 0.8485 | 0.7816 | **0.9285** | 0.8620 ± 0.0371 |
| Gradient Boosting | Black-box | 0.9298 ± 0.0299 | 0.8551 ± 0.0400 | 0.8429 | 0.8230 | 0.8666 | 0.9188 ± 0.0312 |
| Random Forest | Black-box | **0.9329** ± 0.0238 | **0.8681** ± 0.0244 | **0.8516** | **0.8542** | 0.8502 | **0.9228** ± 0.0285 |

</details>

<details>
<summary><b>Taiwan Credit Card Default: all metrics</b></summary>

| Model | Type | AUC | Accuracy | F1 | Precision | Recall | PR-AUC |
|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| SparseLR | Ante-hoc | 0.7436 ± 0.0035 | 0.7241 ± 0.0055 | 0.5112 | 0.4204 | **0.6522** | 0.5000 ± 0.0072 |
| Standard LR | Ante-hoc | 0.7435 ± 0.0035 | 0.7243 ± 0.0052 | 0.5113 | 0.4206 | 0.6520 | 0.5000 ± 0.0072 |
| Decision Tree | Ante-hoc | 0.7697 ± 0.0088 | 0.7472 ± 0.0126 | 0.5230 | 0.4501 | 0.6266 | 0.5199 ± 0.0124 |
| Gradient Boosting | Black-box | **0.7870** ± 0.0071 | **0.8208** ± 0.0024 | 0.4751 | **0.6746** | 0.3666 | **0.5599** ± 0.0071 |
| Random Forest | Black-box | 0.7847 ± 0.0075 | 0.7855 ± 0.0038 | **0.5452** | 0.5132 | 0.5814 | 0.5570 ± 0.0090 |

</details>

<details>
<summary><b>Baselines from Vakrani et al.: all three datasets</b></summary>

| Dataset | Model | AUC | Accuracy | F1 | Precision | Recall |
|:--|:--|:--:|:--:|:--:|:--:|:--:|
| German Credit | **SparseLR (ours)** | 0.7834 ± 0.0224 | 0.709 | 0.6065 | 0.5115 | 0.7467 |
| | LR | 0.7806 ± 0.0145 | 0.742 | 0.5219 | 0.5872 | 0.4733 |
| | DT | 0.6952 ± 0.0261 | 0.709 | 0.3656 | 0.5219 | 0.2967 |
| | XGBoost | 0.7785 ± 0.0121 | 0.746 | 0.5120 | 0.6070 | 0.4500 |
| | MLP | 0.7647 ± 0.0150 | 0.741 | 0.5313 | 0.5841 | 0.4933 |
| Australian Credit | **SparseLR (ours)** | 0.9137 ± 0.0275 | 0.8507 | 0.8471 | 0.7793 | 0.9285 |
| | LR | 0.8845 ± 0.0321 | 0.8232 | 0.8014 | 0.8030 | 0.8047 |
| | DT | 0.8976 ± 0.0290 | 0.8275 | 0.8020 | 0.8187 | 0.7948 |
| | XGBoost | 0.9297 ± 0.0196 | 0.8667 | 0.8495 | 0.8513 | 0.8533 |
| | MLP | 0.8646 ± 0.0180 | 0.7957 | 0.7684 | 0.7732 | 0.7656 |
| Taiwan Credit Card Default | **SparseLR (ours)** | 0.7436 ± 0.0035 | 0.7241 | 0.5112 | 0.4204 | 0.6522 |
| | LR | 0.7427 ± 0.0034 | 0.8065 | 0.3439 | 0.6875 | 0.2294 |
| | DT | 0.7681 ± 0.0087 | 0.8195 | 0.4795 | 0.6619 | 0.3770 |
| | XGBoost | 0.7867 ± 0.0071 | 0.8212 | 0.4780 | 0.6748 | 0.3701 |
| | MLP | 0.7598 ± 0.0085 | 0.8112 | 0.4647 | 0.6239 | 0.3706 |

</details>

<details>
<summary><b>Paper figures: score distribution, performance gap and Vakrani et al. comparison</b></summary>

<p align="center">
  <img src="assets/fig6-cv-distribution.jpg" alt="Box plots of cross-validation AUC per model and dataset" width="75%">
</p>

*Figure 6. Cross-validation AUC by model and dataset.*

<p align="center">
  <img src="assets/fig7-performance-gap.jpg" alt="Ante-hoc and black-box AUC per dataset, with the gap against a 5 percent threshold" width="75%">
</p>

*Figure 7. Best ante-hoc model against best black-box model. On Taiwan the best ante-hoc model is the Decision Tree.*

<p align="center">
  <img src="assets/fig8-vakrani-comparison.jpg" alt="AUC against Vakrani et al. baselines, normal and under simulated macroeconomic stress" width="75%">
</p>

*Figure 8 (German and Australian panels). AUC against Vakrani et al., and under a simulated macroeconomic stress scenario.*

</details>

## The explanation: learned coefficients

Every prediction is explained by one fixed set of weights. A positive weight raises predicted default risk and a negative weight lowers it.

<p align="center">
  <img src="assets/german-coefficients.png" alt="Bar chart of the 15 largest SparseLR coefficients on German Credit" width="90%">
</p>

*The 15 largest weights by magnitude.*

How sparse the model gets depends on the dataset and the tuned penalty:

| Dataset | Non-zero weights | Total features | Zeroed out |
|:--|:--:|:--:|:--:|
| Australian Credit | 42 | 185 | 77% |
| German Credit | 37 | 48 | 23% |
| Taiwan | 40 | 42 | 5% |

<details>
<summary><b>Australian Credit: top 15 coefficients</b></summary>

| Feature | Coefficient | Effect on predicted risk |
|:--|:--:|:--|
| A8 = 1 | +1.6718 | Raises |
| A9 = 1 | +0.5475 | Raises |
| A12 = 3 | +0.2533 | Raises |
| A14 | +0.2345 | Raises |
| A5 = 14 | +0.1964 | Raises |
| A4 = 2 | +0.1906 | Raises |
| A7 = 0.5 | −0.1689 | Lowers |
| A5 = 13 | +0.1520 | Raises |
| A4 = 3 | +0.1349 | Raises |
| A7 = 2.165 | +0.1152 | Raises |
| A10 = 2 | −0.1065 | Lowers |
| A7 = 0.04 | +0.1056 | Raises |
| A7 = 2.46 | +0.1050 | Raises |
| A7 = 6.75 | −0.0920 | Lowers |
| A7 = 11.5 | −0.0900 | Lowers |

</details>

<details>
<summary><b>Taiwan Credit Card Default: top 15 coefficients</b></summary>

| Feature | Coefficient | Effect on predicted risk |
|:--|:--:|:--|
| Education: university | +1.2220 | Raises |
| Education: graduate school | +1.1907 | Raises |
| Payment consistency (std, last 3 payments) | +0.9682 | Raises |
| Education: high school | +0.8984 | Raises |
| PAY_AMT2 | −0.8411 | Lowers |
| PAY_AMT1 | −0.6506 | Lowers |
| Marital status: married | +0.5704 | Raises |
| PAY_AMT3 | −0.5505 | Lowers |
| Marital status: single | +0.4858 | Raises |
| Max payment delay | +0.4579 | Raises |
| PAY_0 | +0.3320 | Raises |
| Utilization, month 1 | −0.3281 | Lowers |
| BILL_AMT3 | +0.1519 | Raises |
| Average utilization | +0.1426 | Raises |
| Credit limit | −0.1387 | Lowers |

</details>

These weights describe associations the model learned, not causal effects. The paper notes that the large education weights on Taiwan are likely an encoding artifact.

## Robustness

Three stress tests, shown at their strongest setting. Lower is better, and values are approximate because they are read from the paper's figures.

| Test | Dataset | SparseLR | Gradient Boosting | Random Forest |
|:--|:--|:--:|:--:|:--:|
| **Gaussian noise**, σ = 0.5<br>AUC degradation | German | **3.1%** | 9.2% | 5.7% |
| | Australian | **2.9%** | 8.5% | 3.2% |
| | Taiwan | 13% | **10%** | 16% |
| **Missing features**, 50% masked<br>AUC degradation | German | **10%** | 17% | 19% |
| | Australian | **10%** | 16% | 11% |
| | Taiwan | 20% | **9%** | 13% |
| **Bounded random perturbation**, ε = 0.5<br>Predicted labels flipped | German | 9.5% | 9% | **5%** |
| | Australian | **6%** | 17% | 11% |
| | Taiwan | 21% | **3%** | 11% |

- **German and Australian:** SparseLR degrades less than both ensembles under noise and heavy feature masking. On German Credit its flip-rate advantage holds up to ε = 0.2.
- **Taiwan:** the advantage does not carry over. Gradient Boosting is the most stable of the three at these settings.

These are random stress tests. They do not measure resistance to gradient-based or other optimisation-driven adversarial attacks, even where a figure label says "attack" or "adversarial".

<details>
<summary><b>Paper figures: full robustness curves</b></summary>

<p align="center">
  <img src="assets/fig5-gaussian-noise.jpg" alt="AUC and AUC degradation against Gaussian noise level for three datasets" width="90%">
</p>

*Figure 5. Gaussian feature noise.*

<p align="center">
  <img src="assets/fig4-missing-data.jpg" alt="AUC degradation against missing feature rate for three datasets" width="70%">
</p>

*Figure 4. Missing features.*

<p align="center">
  <img src="assets/fig3-bounded-perturbation.jpg" alt="Label flip rate and prediction change against perturbation size for three datasets" width="90%">
</p>

*Figure 3. Bounded random perturbations.*

</details>

## Experimental setup

| Model | Tuned hyperparameters | Fixed |
|:--|:--|:--|
| Sparse LR | `C`: 0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10 | `penalty=l1`, `solver=liblinear`, `max_iter=1000` |
| Standard LR | `C`: 0.01, 0.1, 1, 10 | `penalty=l2`, `solver=lbfgs`, `max_iter=1000` |
| Decision Tree | `max_depth`: 3, 5, 7, 10 · `min_samples_split`: 20, 50, 100 | |
| Gradient Boosting | `n_estimators`: 100, 200 · `learning_rate`: 0.05, 0.1, 0.2 · `max_depth`: 3, 5, 7 | |
| Random Forest | `n_estimators`: 100, 200 · `max_depth`: 10, 20, None · `min_samples_split`: 2, 5 | |

**Language:** Python. All models use `random_state=42`, and experiments ran on CPU only.

## Repository contents

| Path | Contents |
|:--|:--|
| [`results/`](results) | Reported cross-validation scores and top SparseLR coefficients as CSV |
| [`scripts/plot_results.py`](scripts/plot_results.py) | Python script that draws the AUC and coefficient charts from those files |
| [`assets/`](assets) | Figures used in this README |

```bash
pip install -r requirements.txt
python scripts/plot_results.py
```

The script plots the published results. It does not train the models.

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

<p align="center">
  <a href="https://link.springer.com/article/10.1007/s43681-026-01322-w">
    <img src="assets/springer-article-page.jpg" alt="Article page on Springer Nature Link: A structurally sparse and robust XAI framework, AI and Ethics, volume 6, article 481 (2026)" width="100%">
  </a>
</p>

The article is available on the publisher's site:
**[link.springer.com/article/10.1007/s43681-026-01322-w](https://link.springer.com/article/10.1007/s43681-026-01322-w)**

© The Author(s), under exclusive licence to Springer Nature Switzerland AG.
