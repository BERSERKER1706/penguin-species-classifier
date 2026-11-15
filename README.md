<div align="center">

# 🐧 Penguin Species Classifier

**Predicting Adelie, Chinstrap and Gentoo penguins from body measurements, using a Random Forest.**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test%20accuracy-100%25-brightgreen)
![License](https://img.shields.io/badge/License-MIT-blue)

</div>

---

## 📌 Overview

A supervised **multi-class classification** project on the Palmer Penguins dataset.
Given a penguin's island, sex and four body measurements, the model predicts which of
three species it belongs to. The project covers the full workflow: data loading and
cleaning, exploration, preprocessing, training, evaluation and interpretation, with
five saved visualisations.

## 📊 Results at a glance

| Metric | Value |
|---|---|
| Penguins after cleaning | **333** |
| Training / test split | **266 / 67** (80 / 20, stratified) |
| Model | Random Forest, 200 trees |
| Test accuracy | **1.00** |
| Precision, recall, F1 | **1.00** for all three species |

| Species | Test samples |
|---|---|
| Adelie | 29 |
| Chinstrap | 14 |
| Gentoo | 24 |

> ⚠️ **Honest note:** a perfect score on 67 test samples is encouraging but not proof of a
> perfect model. See [Limitations](#-limitations-and-next-steps).

## 🖼️ Visualisations

All graphs are generated automatically and saved in [`outputs/`](outputs/).

| | |
|---|---|
| **1. Class distribution**<br>Species counts split by sex<br>![](outputs/01_class_distribution.png) | **2. Feature relationships**<br>Pairplot of the four measurements<br>![](outputs/02_feature_relationships.png) |
| **3. Confusion matrix**<br>Real vs predicted species<br>![](outputs/03_confusion_matrix.png) | **4. Feature importance**<br>Permutation importance<br>![](outputs/04_feature_importance.png) |

**5. Actual vs predicted**

![](outputs/05_actual_vs_predicted.png)

## 🔍 Key findings

- **Gentoo** penguins stand apart clearly: larger flippers and heavier bodies.
- **Adelie and Chinstrap** overlap in body mass but differ in bill length and depth.
- Permutation importance ranks **island, flipper length and bill length** as the most
  important features. Bill depth matters a little, while body mass and sex add almost nothing.
- Island ranks highly because the species are not spread evenly across the islands.

## 🛠️ How it works

```mermaid
flowchart TD
    A([🐧 Start]) --> B[/"Load Palmer Penguins data<br/>CSV, cached as penguins.csv"/]
    B --> C["Clean data<br/>drop rows with missing values<br/>344 → 333 rows"]
    C --> D["Explore data<br/>① class distribution<br/>② feature relationships"]
    D --> E["Split data<br/>80% train (266) · 20% test (67)<br/>stratified, random_state=42"]
    E --> F

    subgraph PIPE ["⚙️ scikit-learn Pipeline"]
        direction TB
        F["Preprocess<br/>one-hot encode island & sex<br/>numeric columns pass through"] --> G["Random Forest<br/>200 trees"]
    end

    G --> H["Predict species<br/>on the 20% test set"]
    H --> I["Evaluate<br/>③ confusion matrix<br/>accuracy & classification report"]
    H --> J["Interpret<br/>④ permutation importance<br/>⑤ actual vs predicted"]
    I --> K([✅ Results: 100% test accuracy])
    J --> K

    classDef data fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e;
    classDef proc fill:#ecfdf5,stroke:#0f766e,color:#134e4a;
    classDef model fill:#fef3c7,stroke:#b45309,color:#78350f;
    classDef endn fill:#0f766e,stroke:#0f766e,color:#ffffff;
    class B,C,D,E data;
    class F proc;
    class G model;
    class H,I,J proc;
    class A,K endn;
```

1. **Load**: downloads the dataset once and caches it as `penguins.csv` (falls back to seaborn's copy if offline).
2. **Clean**: removes rows with missing values.
3. **Explore**: class distribution and pairplot.
4. **Split**: stratified 80/20 train/test split with `random_state=42`.
5. **Preprocess**: one-hot encodes `island` and `sex`; numeric columns pass through unchanged (trees need no scaling).
6. **Train**: `RandomForestClassifier(n_estimators=200)` inside a scikit-learn `Pipeline`, so no test information leaks into training.
7. **Evaluate**: accuracy, classification report, confusion matrix, actual vs predicted.
8. **Interpret**: permutation importance on the test set.

## 🚀 Getting started

**1. Clone the repository**
```bash
git clone https://github.com/BERSERKER1706/penguin-species-classifier.git
cd penguin-species-classifier
```

**2. Install the dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the script**
```bash
python penguin_classifier_fixed.py
```
This prints the accuracy and classification report and saves five graphs to `outputs/`.

**4. Or use the notebook**
```bash
jupyter notebook penguin_data.ipynb
```

## 📁 Project structure

```
penguin-species-classifier/
├── penguin_classifier_fixed.py   # training + graph generation
├── penguin_data.ipynb            # notebook that runs the script and shows graphs
├── outputs/                      # the five generated graphs
├── requirements.txt
├── LICENSE
└── README.md
```

## 🧰 Tech stack

- **Python**
- **pandas** for data handling
- **scikit-learn** for the pipeline, Random Forest and metrics
- **matplotlib** and **seaborn** for visualisation
- **Jupyter Notebook**

## ⚠️ Limitations and next steps

- Small dataset (333 rows), so the test set has only 67 penguins and one split can be lucky.
- A single train/test split. **k-fold cross-validation** would give a more reliable score.
- Default hyperparameters: tune with `GridSearchCV`.
- Only one model tried: compare with Logistic Regression, KNN, SVM and Gradient Boosting.
- Rows with missing values were dropped instead of imputed.
- Predict-on-new-data helper (a small function or web demo) is not built yet.

## 📚 Data source

Palmer Penguins dataset, loaded from the
[seaborn-data repository](https://github.com/mwaskom/seaborn-data).

Original data: Gorman KB, Williams TD, Fraser WR (2014). Collected at Palmer Station,
Antarctica (Palmer Station LTER / US LTER Network). The data is **not** covered by this
project's license.

## 📄 License

The code in this repository is released under the [MIT License](LICENSE).

## 👤 Author

**Sir Skull**: B.Tech Computer Science student, B.K. Birla Institute of Engineering and Technology, Pilani.

GitHub: [@BERSERKER1706](https://github.com/BERSERKER1706)

---

<div align="center">

If you found this useful, give it a ⭐

</div>
