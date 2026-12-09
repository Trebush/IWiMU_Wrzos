import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_validate
)

ML = Path(__file__).resolve().parent
KLASA = "Pandaren"

CECHY = [
    "frakcja",
    "klimat",
    "motyw",
    "preferencja",
    "liczba_form_rasowych"
]

GLEBOKOSCI = [2, 3, 4, 5, 6, 8, None]


def main():
    podzial = json.loads(
        (ML / "podzial.json").read_text(encoding="utf-8")
    )

    train_ids = set(map(str, podzial["train_ids"]))
    test_ids = set(map(str, podzial.get("test_ids", [])))

    if train_ids & test_ids:
        raise ValueError("Zbiory treningowy i testowy nachodzą na siebie")

    dane = pd.read_csv(ML / "dane.csv", encoding="utf-8-sig")

    trening = dane[
        dane["sample_id"].astype(str).isin(train_ids)
    ].copy().reset_index(drop=True)

    if len(trening) != len(train_ids):
        raise ValueError("Brakuje części danych treningowych")

    X = trening[CECHY].copy()
    X["liczba_form_rasowych"] = pd.to_numeric(
        X["liczba_form_rasowych"]
    )
    y = trening["rasa"].astype(str)

    grupy = pd.util.hash_pandas_object(
        X, index=False
    ).to_numpy()

    wzorzec = joblib.load(ML / "model.joblib")

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    wyniki = []

    for glebokosc in GLEBOKOSCI:
        model = clone(wzorzec).set_params(
            drzewo__max_depth=glebokosc,
            drzewo__min_samples_leaf=1
        )

        oceny = cross_validate(
            model,
            X,
            y,
            groups=grupy,
            cv=cv,
            scoring="f1_macro",
            return_train_score=True
        )

        wyniki.append({
            "max_depth": (
                "bez limitu"
                if glebokosc is None
                else str(glebokosc)
            ),
            "f1_trening": oceny["train_score"].mean(),
            "f1_cv": oceny["test_score"].mean(),
            "f1_cv_sd": oceny["test_score"].std()
        })

    tabela = pd.DataFrame(wyniki)

    tabela.to_csv(
        ML / "glebokosc_cv.csv",
        index=False,
        encoding="utf-8-sig"
    )

    x = np.arange(len(tabela))

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        x, tabela["f1_trening"],
        "o-", label="Trening"
    )

    ax.plot(
        x, tabela["f1_cv"],
        "s-", label="Walidacja CV"
    )

    ax.set_xticks(x, tabela["max_depth"])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("max_depth")
    ax.set_ylabel("macro-F1")
    ax.set_title("Głębokość drzewa a wynik walidacji")

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(ML / "glebokosc.png", dpi=160)
    plt.close(fig)


    oof = pd.read_csv(
        ML / "predykcje_oof.csv",
        encoding="utf-8-sig"
    )

    if oof["sample_id"].duplicated().any():
        raise ValueError("Powtarzające się sample_id w OOF")

    oof["sample_id"] = oof["sample_id"].astype(str)

    etykiety = trening[["sample_id", "rasa"]].copy()
    etykiety["sample_id"] = etykiety["sample_id"].astype(str)

    wiersze = etykiety.merge(
        oof, on="sample_id", validate="one_to_one"
    )

    if len(wiersze) != len(trening):
        raise ValueError("Brak części predykcji OOF")

    if not (
        wiersze["rasa"] == wiersze["rasa_prawdziwa"]
    ).all():
        raise ValueError("Niezgodne etykiety treningowe")

    prawda = (wiersze["rasa"] == KLASA).astype(int)

    prawdopodobienstwa = wiersze[f"proba_{KLASA}"]

    fpr, tpr, _ = roc_curve(
        prawda, prawdopodobienstwa
    )

    auc = roc_auc_score(
        prawda, prawdopodobienstwa
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        fpr, tpr,
        label=f"Pandaren — AUC = {auc:.3f}"
    )

    ax.plot(
        [0, 1], [0, 1],
        "--", label="Model losowy"
    )

    ax.set_xlabel("FPR — fałszywe alarmy")
    ax.set_ylabel("TPR — czułość")
    ax.set_title("ROC one-vs-rest — Pandaren")

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(ML / "roc.png", dpi=160)
    plt.close(fig)

    opis = {
        "klasa_dodatnia": KLASA,
        "strategia": "one-vs-rest",
        "support": int(prawda.sum()),
        "zbior": "trening, CV out-of-fold",
        "auc": float(auc)
    }

    (ML / "roc.json").write_text(
        json.dumps(
            opis,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print(tabela.to_string(index=False))
    print("ROC:", KLASA)
    print("Support:", opis["support"])
    print("AUC:", round(auc, 4))
    print("Wykresy zapisane.")


if __name__ == "__main__":
    main()

