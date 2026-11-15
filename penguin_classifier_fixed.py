from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_URL = (
    "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"
)

# FIX 1: __file__ does not exist in Jupyter/Colab/interactive sessions.
try:
    BASE_DIR = Path(__file__).parent
except NameError:
    BASE_DIR = Path.cwd()
OUTPUT_DIR = BASE_DIR / "outputs"
CACHE_FILE = BASE_DIR / "penguins.csv"


def load_data() -> pd.DataFrame:
    # FIX 2: don't depend on the network every run. Download once, cache,
    # and fall back to seaborn's bundled loader / local copy if offline.
    if CACHE_FILE.exists():
        data = pd.read_csv(CACHE_FILE)
    else:
        try:
            data = pd.read_csv(DATA_URL)
            data.to_csv(CACHE_FILE, index=False)
        except Exception:
            data = sns.load_dataset("penguins")
    return data.dropna().reset_index(drop=True)


def save_class_distribution(data: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    sns.countplot(data=data, x="species", hue="sex", palette="Set2")
    plt.title("Penguin species distribution by sex")
    plt.xlabel("Species")
    plt.ylabel("Number of penguins")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_class_distribution.png", dpi=150)
    plt.close()


def save_feature_relationship(data: pd.DataFrame) -> None:
    plot = sns.pairplot(
        data=data,
        vars=["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"],
        hue="species",
        corner=True,
        palette="Set1",
    )
    plot.fig.suptitle("Relationships between penguin measurements", y=1.02)
    # FIX 3: bbox_inches="tight" stops the suptitle/legend being clipped.
    plot.savefig(OUTPUT_DIR / "02_feature_relationships.png", dpi=150, bbox_inches="tight")
    plt.close("all")


def save_confusion_matrix(y_test: pd.Series, predictions) -> None:
    figure, axis = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        cmap="Blues",
        values_format="d",
        ax=axis,
    )
    axis.set_title("Random forest confusion matrix")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "03_confusion_matrix.png", dpi=150)
    plt.close(figure)


def save_feature_importance(
    model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series
) -> None:
    result = permutation_importance(
        model,
        x_test,
        y_test,
        n_repeats=10,
        random_state=42,
        scoring="accuracy",
        n_jobs=-1,
    )
    importance = pd.Series(result.importances_mean, index=x_test.columns).sort_values()
    figure, axis = plt.subplots(figsize=(8, 5))
    importance.plot.barh(ax=axis, color="teal")
    axis.set_title("Permutation feature importance")
    axis.set_xlabel("Mean decrease in accuracy")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "04_feature_importance.png", dpi=150)
    plt.close(figure)


def save_prediction_comparison(y_test: pd.Series, predictions) -> None:
    # FIX 4: the old groupby/barplot silently dropped (Actual, Predicted)
    # pairs with zero count, giving uneven bars. A crosstab keeps every
    # combination so each species group has the same set of bars.
    counts = (
        pd.crosstab(y_test.to_numpy(), predictions)
        .rename_axis(index="Actual", columns="Predicted")
        .stack()
        .reset_index(name="Count")
    )
    figure, axis = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=counts,
        x="Actual",
        y="Count",
        hue="Predicted",
        palette="Set1",
        ax=axis,
    )
    axis.set_title("Actual versus predicted species")
    axis.set_ylabel("Test-set count")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "05_actual_vs_predicted.png", dpi=150)
    plt.close(figure)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = load_data()
    save_class_distribution(data)
    save_feature_relationship(data)

    features = [
        "island",
        "bill_length_mm",
        "bill_depth_mm",
        "flipper_length_mm",
        "body_mass_g",
        "sex",
    ]
    target = "species"
    x_train, x_test, y_train, y_test = train_test_split(
        data[features],
        data[target],
        test_size=0.2,
        random_state=42,
        stratify=data[target],
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), ["island", "sex"]),
        ],
        remainder="passthrough",
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]
    )
    model.fit(x_train, y_train)

    # FIX 5: predict once and reuse (was recomputed 4 times).
    predictions = model.predict(x_test)

    save_confusion_matrix(y_test, predictions)
    save_feature_importance(model, x_test, y_test)
    save_prediction_comparison(y_test, predictions)

    print(f"Downloaded rows: {len(data)}")
    print(f"Training rows: {len(x_train)} | Test rows: {len(x_test)}")
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.3f}")
    print(classification_report(y_test, predictions))
    print(f"Saved five graphs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
