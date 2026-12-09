"""Trening drzewa i zapis reguł. Uruchom: python ml/trening.py."""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

KATALOG_PROJEKTU = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KATALOG_PROJEKTU / "se"))
from silnik import opisz_regule, wczytaj_baze, wnioskuj_w_przod  # noqa: E402


def sciezka_drzewa(drzewo, cechy, wartosci):
    """Odtwarza dokładnie warunki węzłów odwiedzonych przez jeden przykład."""
    struktura = drzewo.tree_
    wezel = 0
    warunki = []
    szczegoly = []
    while struktura.children_left[wezel] != struktura.children_right[wezel]:
        indeks_cechy = struktura.feature[wezel]
        prog = float(struktura.threshold[wezel])
        wartosc = float(wartosci[indeks_cechy])
        if wartosc <= prog:
            operator = "<="
            nastepny = struktura.children_left[wezel]
        else:
            operator = ">"
            nastepny = struktura.children_right[wezel]
        warunki.append(f"{cechy[indeks_cechy]} {operator} {prog:.2f}")
        szczegoly.append({
            "node": int(wezel),
            "feature": cechy[indeks_cechy],
            "operator": operator,
            "threshold": prog,
            "value": wartosc,
        })
        wezel = nastepny
    return warunki, szczegoly, int(wezel)


def porownaj_przypadki(baza, trening, wejscia, pipeline, predykcje):
    """Wybiera trzy przykłady treningowe do porównania z regułami eksperta."""
    cel = baza["cel"]
    etykiety = trening[cel].tolist()
    zgodne = [i for i, wynik in enumerate(predykcje) if wynik == etykiety[i]]
    rozne = [i for i, wynik in enumerate(predykcje) if wynik != etykiety[i]]
    wybrane = []
    for indeks in zgodne:
        if not wybrane or etykiety[indeks] != etykiety[wybrane[0]]:
            wybrane.append(indeks)
        if len(wybrane) == 2:
            break
    if rozne:
        wybrane.append(rozne[0])
    for indeks in range(len(trening)):
        if len(wybrane) == 3:
            break
        if indeks not in wybrane:
            wybrane.append(indeks)

    przygotowanie = pipeline.named_steps["przygotowanie"]
    drzewo = pipeline.named_steps["drzewo"]
    cechy = przygotowanie.get_feature_names_out().tolist()
    wartosci = przygotowanie.transform(trening[wejscia])
    po_id = {r["id"]: r for r in baza["reguly"]}
    porownania = []
    for indeks in wybrane:
        wiersz = trening.iloc[indeks]
        fakty = wiersz[wejscia].to_dict()
        wynik_eksperta, slad = wnioskuj_w_przod(baza, fakty)
        assert wynik_eksperta.get(cel) == wiersz[cel]
        warunki, szczegoly, lisc = sciezka_drzewa(drzewo, cechy, wartosci[indeks])
        liczebnosci = drzewo.tree_.value[lisc][0] * drzewo.tree_.weighted_n_node_samples[lisc]
        klasy_liscia = {
            str(klasa): int(round(liczebnosc))
            for klasa, liczebnosc in zip(drzewo.classes_, liczebnosci)
            if liczebnosc > 0
        }
        maksimum = max(klasy_liscia.values())
        remis = [klasa for klasa, liczba in klasy_liscia.items() if liczba == maksimum]
        zgodnosc = str(predykcje[indeks]) == wiersz[cel]
        interpretacja = (
            "Ścieżka drzewa daje tę samą rasę co reguły eksperta."
            if zgodnosc else
            "Drzewo ograniczone do głębokości 4 łączy w jednym liściu różne klasy. "
            "Przewidywana klasa różni się od etykiety ustalonej regułami eksperta."
        )
        interpretacja += (
            f" Liczebność liścia wynosi {int(drzewo.tree_.n_node_samples[lisc])}, "
            f"a liczba reprezentowanych klas wynosi {len(klasy_liscia)}."
        )
        if len(remis) > 1:
            interpretacja += (
                f" Remis {len(remis)} klas z liczebnością {maksimum} rozstrzyga "
                f"kolejność classes_, dlatego wybrano etykietę „{predykcje[indeks]}”."
            )
        porownania.append({
            "sample_id": int(wiersz["sample_id"]),
            "input": fakty,
            "expert_label": str(wiersz[cel]),
            "prediction": str(predykcje[indeks]),
            "zgodne": zgodnosc,
            "expert_ruleids": slad,
            "expert_rules": [opisz_regule(po_id[id_]) for id_ in slad],
            "tree_path": warunki,
            "tree_path_details": szczegoly,
            "leaf_node": lisc,
            "leaf_samples": int(drzewo.tree_.n_node_samples[lisc]),
            "leaf_class_counts": klasy_liscia,
            "interpretacja": interpretacja,
        })
    return porownania


def trenuj(baza, dane, podzial):
    """Dopasowuje kodowanie i drzewo wyłącznie do identyfikatorów treningowych."""
    wejscia = [nazwa for nazwa, opis in baza["atrybuty"].items()
               if opis["typ"] != "wniosek"]
    symboliczne = [nazwa for nazwa in wejscia
                  if baza["atrybuty"][nazwa]["typ"] == "wybor"]
    train_ids = podzial["train_ids"]
    if len(train_ids) != len(set(train_ids)):
        raise ValueError("Identyfikatory treningowe muszą być unikalne.")
    if set(train_ids) & set(podzial["test_ids"]):
        raise ValueError("Zbiory treningowy i testowy mają wspólne identyfikatory.")
    if dane["sample_id"].duplicated().any():
        raise ValueError("Kolumna sample_id musi być unikalna.")
    trening = dane.set_index("sample_id", drop=False).loc[train_ids].copy()
    X_train = trening[wejscia]
    y_train = trening[baza["cel"]]
    przygotowanie = ColumnTransformer(
        [("wybory", OneHotEncoder(handle_unknown="ignore", sparse_output=False), symboliczne)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    drzewo = DecisionTreeClassifier(max_depth=4, criterion="gini", random_state=42)
    pipeline = Pipeline([("przygotowanie", przygotowanie), ("drzewo", drzewo)])
    pipeline.fit(X_train, y_train)
    predykcje = pipeline.predict(X_train)
    cechy = przygotowanie.get_feature_names_out().tolist()
    indeks_korzenia = int(drzewo.tree_.feature[0])
    raport = {
        "cechy": wejscia,
        "cechy_symboliczne": symboliczne,
        "cechy_po_kodowaniu": cechy,
        "criterion": drzewo.criterion,
        "max_depth": drzewo.max_depth,
        "random_state": drzewo.random_state,
        "depth": int(drzewo.get_depth()),
        "leaves": int(drzewo.get_n_leaves()),
        "root_feature": cechy[indeks_korzenia] if indeks_korzenia >= 0 else None,
        "train_count": len(trening),
        "train_accuracy": float(accuracy_score(y_train, predykcje)),
        "klasy": drzewo.classes_.tolist(),
        "train_ids": [int(id_) for id_ in train_ids],
        "porownania": porownaj_przypadki(baza, trening, wejscia, pipeline, predykcje),
    }
    return pipeline, raport


def zapisz_wyniki(pipeline, raport, katalog):
    """Zapisuje tekst drzewa, rysunek i raport treningu."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    katalog = Path(katalog)
    katalog.mkdir(parents=True, exist_ok=True)
    drzewo = pipeline.named_steps["drzewo"]
    cechy = raport["cechy_po_kodowaniu"]
    tekst = export_text(drzewo, feature_names=cechy, max_depth=drzewo.get_depth(), decimals=2)
    (katalog / "drzewo.txt").write_text(tekst, encoding="utf-8")
    (katalog / "wyniki_treningu.json").write_text(
        json.dumps(raport, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    etykiety = [cecha.replace("_", "_\n", 1) for cecha in cechy]
    fig, ax = plt.subplots(figsize=(10, 8))
    opisy = plot_tree(
        drzewo, feature_names=etykiety, class_names=drzewo.classes_.tolist(),
        filled=True, rounded=True, impurity=True, precision=2, fontsize=15, ax=ax,
    )
    for opis in opisy:
        etykieta = opis.get_text().strip()
        if etykieta in ("True", "False"):
            x, y = opis.get_position()
            przesuniecie = -0.10 if etykieta == "True" else 0.10
            opis.set_position((x + przesuniecie, y))
        # Pełne wektory liczebności są pomijane, aby zachować czytelność klas i progów.
        linie = opis.get_text().splitlines()
        tekst_opisu = []
        w_wektorze = False
        for linia in linie:
            if linia.startswith("value ="):
                w_wektorze = "]" not in linia
                continue
            if w_wektorze:
                w_wektorze = "]" not in linia
                continue
            tekst_opisu.append(linia)
        opis.set_text("\n".join(tekst_opisu))
    fig.tight_layout(pad=0.4)
    fig.savefig(katalog / "drzewo.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    katalog = Path(__file__).resolve().parent
    baza = wczytaj_baze(KATALOG_PROJEKTU / "wiedza" / "moja dziedzina.json")
    dane = pd.read_csv(katalog / "dane.csv")
    podzial = json.loads((katalog / "podzial.json").read_text(encoding="utf-8"))
    pipeline, raport = trenuj(baza, dane, podzial)
    zapisz_wyniki(pipeline, raport, katalog)
    print(f"Trening: {raport['train_count']} przykładów, {len(raport['cechy'])} cech wejściowych.")
    print(f"Głębokość: {raport['depth']}, liście: {raport['leaves']}.")
    print(f"Zgodność na zbiorze treningowym: {raport['train_accuracy']:.4f}.")
    print("Zapisano ml/drzewo.txt, ml/drzewo.png i ml/wyniki_treningu.json.")


if __name__ == "__main__":
    main()
