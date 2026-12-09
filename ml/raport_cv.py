import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold


ML = Path(__file__).resolve().parent
SEED = 42

CECHY = [
    "frakcja",
    "klimat",
    "motyw",
    "preferencja",
    "liczba_form_rasowych",
]


def main():
    dane = pd.read_csv(
        ML / "dane.csv",
        encoding="utf-8-sig"
    )

    podzial = json.loads(
        (ML / "podzial.json").read_text(
            encoding="utf-8"
        )
    )

    train_ids = set(map(str, podzial["train_ids"]))
    test_ids = set(
        map(str, podzial.get("test_ids", []))
    )

    if not train_ids or train_ids & test_ids:
        raise ValueError("Niepoprawny podział danych")

    wymagane = ["sample_id", *CECHY, "rasa"]

    if not set(wymagane).issubset(dane.columns):
        raise ValueError("Brak wymaganych kolumn")

    if dane["sample_id"].duplicated().any():
        raise ValueError("Powtarzające się sample_id")

    trening = dane.loc[
        dane["sample_id"].astype(str).isin(train_ids),
        wymagane
    ].copy().reset_index(drop=True)

    if len(trening) != len(train_ids):
        raise ValueError("Brak części train_ids")

    if trening.isna().any().any():
        raise ValueError("Brakujące wartości")

    trening["liczba_form_rasowych"] = pd.to_numeric(
        trening["liczba_form_rasowych"]
    )

    X = trening[CECHY]
    y = trening["rasa"].astype(str)

    grupy = pd.util.hash_pandas_object(
        X, index=False
    ).to_numpy()

    wzorzec = joblib.load(ML / "model.joblib")
    klasy = [str(k) for k in wzorzec.classes_]

    przewidziane = np.empty(len(y), dtype=object)
    prawdopodobienstwa = np.zeros(
        (len(y), len(klasy))
    )
    foldy = np.zeros(len(y), dtype=int)

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )

    for numer, (idx_ucz, idx_wal) in enumerate(
        cv.split(X, y, groups=grupy), 1
    ):
        if set(grupy[idx_ucz]) & set(grupy[idx_wal]):
            raise RuntimeError("Wykryto przeciek grup")

        model = clone(wzorzec)

        model.fit(
            X.iloc[idx_ucz],
            y.iloc[idx_ucz]
        )

        przewidziane[idx_wal] = model.predict(
            X.iloc[idx_wal]
        )

        foldy[idx_wal] = numer

        proba = model.predict_proba(
            X.iloc[idx_wal]
        )

        for j, nazwa in enumerate(model.classes_):
            kolumna = klasy.index(str(nazwa))
            prawdopodobienstwa[idx_wal, kolumna] = (
                proba[:, j]
            )

    if np.any(foldy == 0):
        raise RuntimeError("Brak predykcji dla części danych")

    przewidziane = np.asarray(
        przewidziane, dtype=str
    )

    predykcje = pd.DataFrame({
        "sample_id": trening["sample_id"],
        "fold": foldy,
        "rasa_prawdziwa": y,
        "rasa_przewidziana": przewidziane
    })

    for j, nazwa in enumerate(klasy):
        predykcje[f"proba_{nazwa}"] = (
            prawdopodobienstwa[:, j]
        )

    predykcje.to_csv(
        ML / "predykcje_oof.csv",
        index=False,
        encoding="utf-8-sig"
    )

    macierz = confusion_matrix(
        y, przewidziane, labels=klasy
    )

    pd.DataFrame(
        macierz,
        index=klasy,
        columns=klasy
    ).rename_axis(
        index="klasa_prawdziwa",
        columns="klasa_przewidywana"
    ).to_csv(
        ML / "macierz_pomylek.csv",
        encoding="utf-8-sig"
    )

    raport_tekst = classification_report(
        y,
        przewidziane,
        labels=klasy,
        zero_division=0
    )

    (ML / "raport_klas.txt").write_text(
        raport_tekst,
        encoding="utf-8"
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y,
            przewidziane,
            labels=klasy,
            zero_division=0
        )
    )

    raport = []
    n = len(y)

    for i, rasa in enumerate(klasy):
        tp = int(macierz[i, i])
        fn = int(macierz[i, :].sum() - tp)
        fp = int(macierz[:, i].sum() - tp)
        tn = n - tp - fn - fp

        raport.append({
            "rasa": rasa,
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "specificity": (
                tn / (tn + fp) if tn + fp else None
            ),
            "f1": float(f1[i]),
            "support": int(support[i]),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn
        })

    pd.DataFrame(raport).to_csv(
        ML / "raport_klas.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f"
    )

    fig, ax = plt.subplots(figsize=(12, 10))
    obraz = ax.imshow(macierz, cmap="Blues")
    fig.colorbar(obraz, ax=ax)

    ax.set_xticks(
        range(len(klasy)),
        labels=klasy,
        rotation=45,
        ha="right"
    )
    ax.set_yticks(range(len(klasy)), labels=klasy)

    ax.set_xlabel("Przewidywana rasa")
    ax.set_ylabel("Prawdziwa rasa")
    ax.set_title("Macierz pomyłek — CV out-of-fold")

    for i in range(len(klasy)):
        for j in range(len(klasy)):
            if macierz[i, j]:
                ax.text(
                    j, i, str(macierz[i, j]),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=(
                        "white"
                        if macierz[i, j] > macierz.max() / 2
                        else "black"
                    )
                )

    fig.tight_layout()
    fig.savefig(
        ML / "macierz_pomylek.png",
        dpi=160
    )
    plt.close(fig)

    bledy = macierz.copy()
    np.fill_diagonal(bledy, 0)

    if bledy.max():
        i, j = np.unravel_index(
            bledy.argmax(), bledy.shape
        )
        najwieksza_pomylka = {
            "prawdziwa": klasy[i],
            "przewidziana": klasy[j],
            "liczba": int(bledy[i, j])
        }
    else:
        najwieksza_pomylka = None

    wyniki = {
        "zbior": "train_ids — CV out-of-fold",
        "n_trening": n,
        "accuracy": float(
            accuracy_score(y, przewidziane)
        ),
        "macro_f1": float(
            f1_score(
                y, przewidziane,
                labels=klasy,
                average="macro",
                zero_division=0
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y, przewidziane
            )
        ),
        "najwieksza_pomylka": najwieksza_pomylka
    }

    (ML / "raport_cv.json").write_text(
        json.dumps(
            wyniki,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print(raport_tekst)
    print("Accuracy:", round(wyniki["accuracy"], 4))
    print("Macro-F1:", round(wyniki["macro_f1"], 4))
    print(
        "Balanced accuracy:",
        round(wyniki["balanced_accuracy"], 4)
    )
    print(
        "Najwieksza pomylka:",
        najwieksza_pomylka or "brak"
    )


if __name__ == "__main__":
    main()

