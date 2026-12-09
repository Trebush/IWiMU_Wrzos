import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


ML = Path(__file__).resolve().parent

CECHY = [
    "frakcja",
    "klimat",
    "motyw",
    "preferencja",
    "liczba_form_rasowych"
]

KATEGORIE = CECHY[:-1]
ETYKIETA = "rasa"
SEED = 42


def main():
    dane = pd.read_csv(ML / "dane.csv", encoding="utf-8-sig")

    podzial = json.loads(
        (ML / "podzial.json").read_text(encoding="utf-8")
    )

    potrzebne = ["sample_id", *CECHY, ETYKIETA]

    if any(n not in dane.columns for n in potrzebne):
        raise ValueError(f"W dane.csv muszą być kolumny: {potrzebne}")

    if dane["sample_id"].duplicated().any():
        raise ValueError("Powtarzające się sample_id w dane.csv")

    if "train_ids" not in podzial:
        raise ValueError("Brak train_ids w podzial.json")

    train_ids = set(map(str, podzial["train_ids"]))
    test_ids = set(map(str, podzial.get("test_ids", [])))

    if not train_ids or train_ids & test_ids:
        raise ValueError("Błędny podział zbioru danych")

    trening = dane.loc[
        dane["sample_id"].astype(str).isin(train_ids),
        potrzebne
    ].copy().reset_index(drop=True)

    if len(trening) != len(train_ids):
        raise ValueError("Nie wszystkie train_ids występują w CSV")

    if trening.isna().any().any():
        raise ValueError("Brakujące wartości w treningu")

    trening["liczba_form_rasowych"] = pd.to_numeric(
        trening["liczba_form_rasowych"],
        errors="raise"
    )

    X = trening[CECHY]
    y = trening[ETYKIETA].astype(str)
    klasy = sorted(y.unique())

    grupy = pd.util.hash_pandas_object(
        X, index=False
    ).to_numpy()

    model = Pipeline([
        ("kodowanie", ColumnTransformer([
            ("kategorie",
             OneHotEncoder(handle_unknown="ignore"),
             KATEGORIE),
            ("liczba", "passthrough",
             ["liczba_form_rasowych"])
        ])),
        ("drzewo", DecisionTreeClassifier(
            criterion="gini",
            random_state=SEED
        ))
    ])

    siatka = {
        "drzewo__max_depth": [2, 3, 4, 5, 6, 8, None],
        "drzewo__min_samples_leaf": [1, 5, 10]
    }

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )

    def macro_f1(estymator, X_val, y_val):
        prognoza = estymator.predict(X_val)
        return f1_score(
            y_val,
            prognoza,
            labels=klasy,
            average="macro",
            zero_division=0
        )

    search = GridSearchCV(
        estimator=model,
        param_grid=siatka,
        scoring=macro_f1,
        cv=cv,
        refit=False,
        return_train_score=True,
        n_jobs=1,
        error_score="raise"
    )

    search.fit(X, y, groups=grupy)

    wyniki = pd.DataFrame(search.cv_results_)

    tabela = pd.DataFrame({
        "max_depth": wyniki["param_drzewo__max_depth"].map(
            lambda n: "bez limitu"
            if n is None or pd.isna(n)
            else str(int(n))
        ),
        "min_samples_leaf": wyniki[
            "param_drzewo__min_samples_leaf"
        ].astype(int),
        "f1_macro_trening": wyniki["mean_train_score"],
        "f1_macro_cv_srednia": wyniki["mean_test_score"],
        "f1_macro_cv_sd": wyniki["std_test_score"],
        "miejsce_cv": wyniki["rank_test_score"].astype(int)
    })

    tabela.to_csv(
        ML / "wyniki_cv.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f"
    )

    najlepszy_wynik = float(
        wyniki["mean_test_score"].max()
    )

    kandydaci = np.flatnonzero(np.isclose(
        wyniki["mean_test_score"].to_numpy(dtype=float),
        najlepszy_wynik
    ))

    najlepszy = None

    for idx in kandydaci:
        parametry = search.cv_results_["params"][int(idx)]

        dopasowany = clone(model).set_params(
            **parametry
        ).fit(X, y)

        drzewo = dopasowany.named_steps["drzewo"]

        klucz = (
            int(drzewo.get_n_leaves()),
            int(drzewo.get_depth()),
            int(idx)
        )

        if najlepszy is None or klucz < najlepszy[0]:
            najlepszy = (
                klucz, dopasowany, parametry, int(idx)
            )

    _, pipeline, parametry, idx = najlepszy

    joblib.dump(pipeline, ML / "model.joblib")

    (ML / "klasy.json").write_text(
        json.dumps(
            {"klasy": list(map(str, pipeline.classes_))},
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    podsumowanie = {
        "model": "DecisionTreeClassifier",
        "metryka_wyboru": "macro-F1",
        "walidacja": "StratifiedGroupKFold, 5 foldów, seed=42",
        "n_trening": len(trening),
        "n_konfiguracji": len(tabela),
        "parametry": parametry,
        "f1_macro_cv": float(
            wyniki.iloc[idx]["mean_test_score"]
        ),
        "f1_macro_cv_sd": float(
            wyniki.iloc[idx]["std_test_score"]
        ),
        "glebokosc_drzewa": int(
            pipeline.named_steps["drzewo"].get_depth()
        ),
        "liczba_lisci": int(
            pipeline.named_steps["drzewo"].get_n_leaves()
        ),
        "test": "Zamknięty do Z6"
    }

    (ML / "model_info.json").write_text(
        json.dumps(
            podsumowanie,
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    print("Sprawdzono konfiguracji:", len(tabela))
    print("Najlepsze parametry:", parametry)
    print(
        "Macro-F1 (CV):",
        round(podsumowanie["f1_macro_cv"], 4)
    )
    print("Zapisano model i wyniki.")
    print("Zbiór testowy pozostaje zamknięty do Z6.")


if __name__ == "__main__":
    main()

