"""Dane Z4 z pełnej enumeracji wejść bazy World of Warcraft.

Uruchom: python ml/generator.py
Etykiety nadaje silnik regułowy. Podział testowy pozostaje odłożony do Z6.
"""
import json
import math
import sys
from hashlib import sha256
from itertools import product
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

KATALOG_PROJEKTU = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KATALOG_PROJEKTU / "se"))
from silnik import wczytaj_baze, wnioskuj_w_przod  # noqa: E402

SEED = 42
TEST_SIZE = 0.5


def generuj(baza):
    """Zwraca (DataFrame z etykietami, lista kombinacji bez decyzji).

    Uwzględnia wszystkie wartości wyborów i wszystkie liczby całkowite
    w zamkniętych zakresach. sample_id to pozycja w pełnej enumeracji,
    dlatego dane.csv może zawierać przerwy w identyfikatorach.
    """
    wejscia = [nazwa for nazwa, opis in baza["atrybuty"].items() if opis["typ"] != "wniosek"]
    cel = baza["cel"]
    if not wejscia or {"sample_id", "label_source"}.intersection([*wejscia, cel]):
        raise ValueError("Baza wymaga wejść o nazwach innych niż sample_id i label_source.")
    domeny = []
    for nazwa in wejscia:
        opis = baza["atrybuty"][nazwa]
        if opis["typ"] == "liczba":
            minimum, maksimum = opis.get("zakres", (opis.get("min"), opis.get("max")))
            if not all(isinstance(wartosc, int) and not isinstance(wartosc, bool)
                       for wartosc in (minimum, maksimum)) or minimum > maksimum:
                raise ValueError(f"{nazwa}: enumeracja wymaga całkowitego zakresu [min, max].")
            domeny.append(range(minimum, maksimum + 1))
        elif opis["typ"] == "wybor" and opis.get("wartosci"):
            domeny.append(opis["wartosci"])
        else:
            raise ValueError(f"{nazwa}: nieobsługiwana lub pusta dziedzina wejściowa.")

    wiersze = []
    luki = []
    for sample_id, wartosci in enumerate(product(*domeny), start=1):
        wejscie = dict(zip(wejscia, wartosci))
        fakty, _ = wnioskuj_w_przod(baza, wejscie)
        if fakty.get(cel) is None:
            luki.append({"sample_id": sample_id, **wejscie})
        else:
            wiersze.append({"sample_id": sample_id, **wejscie,
                            cel: fakty[cel], "label_source": "rule_engine"})
    dane = pd.DataFrame(wiersze, columns=["sample_id", *wejscia, cel, "label_source"])
    return dane, luki


def podziel(dane, wejscia, cel, seed=SEED, test_size=TEST_SIZE,
            poprzedni_podzial=None, poprzednie_dane=None):
    """Dzieli warstwowo grupy identycznych wejść i zwraca ich identyfikatory.

    Identyczne wejścia muszą mieć zgodną etykietę. Cała grupa trafia do jednej
    części. Kontrola reprezentacji klas zapobiega zapisaniu podziału, w którym
    którejś klasy zabrakło w treningu lub w odłożonym teście. Przy rozszerzeniu
    danych poprzednie przydziały pozostają zamrożone. Losujemy tylko nowe grupy.
    """
    wymagane = ["sample_id", *wejscia, cel]
    if not wejscia or not set(wymagane).issubset(dane.columns):
        raise ValueError("Brakuje wymaganych kolumn identyfikatora, wejść lub etykiety.")
    if dane.empty or dane[wymagane].isna().any().any():
        raise ValueError("Podział wymaga niepustych danych bez brakujących wartości.")
    if dane["sample_id"].duplicated().any() or not pd.api.types.is_integer_dtype(dane["sample_id"]):
        raise ValueError("sample_id musi zawierać unikatowe identyfikatory całkowite.")
    if not 0 < test_size < 1:
        raise ValueError("test_size musi należeć do przedziału (0, 1).")

    grupy = dane.groupby(wejscia, sort=False, dropna=False).agg(
        etykieta=(cel, "first"),
        liczba_etykiet=(cel, "nunique"),
        identyfikatory=("sample_id", list),
    ).reset_index()
    if grupy["liczba_etykiet"].gt(1).any():
        raise ValueError("Identyczne wejścia mają sprzeczne etykiety.")
    liczebnosci = grupy["etykieta"].value_counts()
    liczba_testowych = math.ceil(len(grupy) * test_size)
    if liczebnosci.min() < 2:
        raise ValueError("Każda klasa wymaga co najmniej dwóch różnych grup wejść.")
    if min(liczba_testowych, len(grupy) - liczba_testowych) < len(liczebnosci):
        raise ValueError("Wybrany rozmiar podziału nie pomieści wszystkich klas w obu częściach.")

    zachowane = None
    if (poprzedni_podzial is None) != (poprzednie_dane is None):
        raise ValueError("Zachowanie podziału wymaga poprzednich danych i identyfikatorów.")
    if poprzedni_podzial is None:
        train_grupy, test_grupy = train_test_split(
            grupy, test_size=test_size, random_state=seed, stratify=grupy["etykieta"],
        )
    else:
        if any(poprzedni_podzial.get(k) != v for k, v in
               (("wejscia", list(wejscia)), ("cel", cel), ("seed", seed), ("test_size", test_size))):
            raise ValueError("Zmieniono cechy, cel lub parametry zamrożonego podziału.")
        stare_train = set(poprzedni_podzial["train_ids"])
        stare_test = set(poprzedni_podzial["test_ids"])
        stare_id = stare_train | stare_test
        if (stare_train & stare_test or poprzednie_dane["sample_id"].duplicated().any()
                or stare_id != set(poprzednie_dane["sample_id"])):
            raise ValueError("Poprzedni podział jest niekompletny lub nierozłączny.")
        if not stare_id.issubset(set(dane["sample_id"])):
            raise ValueError("Nie wolno usuwać przypadków z zamrożonego podziału.")
        stare = poprzednie_dane.set_index("sample_id").sort_index()[[*wejscia, cel]]
        nowe = dane.set_index("sample_id").loc[stare.index, [*wejscia, cel]]
        try:
            pd.testing.assert_frame_equal(stare, nowe, check_dtype=False)
        except AssertionError as blad:
            raise ValueError("Zmieniono wejścia lub etykiety wcześniej odłożonych przypadków.") from blad

        def przydzial(identyfikatory):
            zbior = set(identyfikatory)
            if zbior & stare_train and zbior & stare_test:
                raise ValueError("Identyczne wejścia znalazły się w obu częściach starego podziału.")
            return "train" if zbior & stare_train else "test" if zbior & stare_test else "nowe"

        gdzie = grupy["identyfikatory"].map(przydzial)
        train_grupy = grupy[gdzie.eq("train")]
        test_grupy = grupy[gdzie.eq("test")]
        nowe_grupy = grupy[gdzie.eq("nowe")]
        if not nowe_grupy.empty:
            nowe_train, nowe_test = train_test_split(
                nowe_grupy, test_size=test_size, random_state=seed,
                stratify=nowe_grupy["etykieta"],
            )
            train_grupy = pd.concat([train_grupy, nowe_train])
            test_grupy = pd.concat([test_grupy, nowe_test])
        zachowane = poprzedni_podzial.get("pierwotny_podzial", {
            "train_ids": sorted(stare_train), "test_ids": sorted(stare_test),
        })
    klasy = set(liczebnosci.index)
    if set(train_grupy["etykieta"]) != klasy or set(test_grupy["etykieta"]) != klasy:
        raise ValueError("Podział nie zachował wszystkich klas. Zmień test_size.")
    train_ids = sorted(int(identyfikator) for grupa in train_grupy["identyfikatory"] for identyfikator in grupa)
    test_ids = sorted(int(identyfikator) for grupa in test_grupy["identyfikatory"] for identyfikator in grupa)
    trening = dane[dane["sample_id"].isin(train_ids)]
    test = dane[dane["sample_id"].isin(test_ids)]
    liczebnosci_klas = {}
    for etykieta in sorted(klasy):
        liczebnosci_klas[str(etykieta)] = {
            "wszystkie": int(dane[cel].eq(etykieta).sum()),
            "unikalne": int(liczebnosci[etykieta]),
            "trening": int(trening[cel].eq(etykieta).sum()),
            "test": int(test[cel].eq(etykieta).sum()),
        }
    wynik = {
        "train_ids": train_ids,
        "test_ids": test_ids,
        "seed": seed,
        "test_size": test_size,
        "cel": cel,
        "wejscia": list(wejscia),
        "grupowanie": "Identyczne wartości wszystkich wejść tworzą jedną grupę.",
        "stratyfikacja": "train_test_split na grupach, stratify według etykiety grupy.",
        "test_odlozony_do": "Z6",
        "liczebnosci_klas": liczebnosci_klas,
    }
    if zachowane is not None:
        wynik["pierwotny_podzial"] = zachowane
        wynik["rozszerzenie"] = (
            "Wcześniejsze ID zachowują przydział i treść. Nowe grupy podzielono "
            "warstwowo z tym samym ziarnem. Nie oceniano predykcji na teście."
        )
    return wynik


def slownik_danych(baza):
    kolumny = {
        "sample_id": {"rola": "identyfikator", "typ": "integer", "do_modelu": False,
                      "opis": "Pozycja kombinacji w pełnej enumeracji, numeracja od 1."},
    }
    for nazwa, opis in baza["atrybuty"].items():
        if opis["typ"] == "wniosek":
            continue
        kolumna = {"rola": "cecha", "typ": opis["typ"], "do_modelu": True,
                   "opis": opis["pytanie"]}
        if opis["typ"] == "liczba":
            kolumna["zakres"] = opis.get("zakres", [opis.get("min"), opis.get("max")])
            kolumna["wartosci_generowane"] = "Liczby całkowite w zakresie domkniętym."
        else:
            kolumna["wartosci"] = opis["wartosci"]
        kolumny[nazwa] = kolumna
    cel = baza["cel"]
    kolumny[cel] = {"rola": "etykieta", "typ": "kategoria", "do_modelu": False,
                    "wartosci": baza["atrybuty"][cel]["wartosci"],
                    "opis": "Decyzja ustalona przez silnik wnioskujący w przód."}
    kolumny["label_source"] = {"rola": "pochodzenie_etykiety", "typ": "tekst", "do_modelu": False,
                               "wartosci": ["rule_engine"], "opis": "Źródło etykiety celu."}
    return {"plik": "dane.csv", "kodowanie": "UTF-8", "separator": ",", "kolumny": kolumny}


def zapisz_json(sciezka, obiekt):
    sciezka.write_text(json.dumps(obiekt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    plik_bazy = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        KATALOG_PROJEKTU / "wiedza" / "moja dziedzina.json"
    )
    baza = wczytaj_baze(plik_bazy)
    dane, luki = generuj(baza)
    wejscia = [nazwa for nazwa, opis in baza["atrybuty"].items() if opis["typ"] != "wniosek"]
    cel = baza["cel"]
    katalog = Path(__file__).resolve().parent
    plik_danych, plik_podzialu = katalog / "dane.csv", katalog / "podzial.json"
    if plik_danych.exists() != plik_podzialu.exists():
        raise ValueError("Do zachowania podziału potrzebne są jednocześnie dane.csv i podzial.json.")
    poprzednie_dane = pd.read_csv(plik_danych) if plik_danych.exists() else None
    poprzedni_podzial = json.loads(plik_podzialu.read_text(encoding="utf-8")) if plik_podzialu.exists() else None
    podzial = podziel(dane, wejscia, cel, poprzedni_podzial=poprzedni_podzial,
                      poprzednie_dane=poprzednie_dane)
    unikalne_w_klasach = [opis["unikalne"] for opis in podzial["liczebnosci_klas"].values()]
    metadane = {
        "baza": plik_bazy.name,
        "sha256_bazy": sha256(plik_bazy.read_bytes()).hexdigest(),
        "nazwa_systemu": baza["nazwa"],
        "cel": cel,
        "wejscia": wejscia,
        "kolumny_techniczne": ["sample_id", "label_source"],
        "label_source": "rule_engine",
        "metoda": "Pełna enumeracja iloczynu kartezjańskiego domen wejść.",
        "kolejnosc": "Kolejność atrybutów i wartości w JSON, liczby rosnąco.",
        "domena_liczbowa": "Wszystkie liczby całkowite w zadeklarowanych zakresach domkniętych.",
        "szum": 0.0,
        "seed": SEED,
        "znaczenie_seed": "Ziarno podziału warstwowego. Enumeracja danych jest deterministyczna.",
        "wszystkie_kombinacje": len(dane) + len(luki),
        "liczba_wierszy": len(dane),
        "liczba_luk": len(luki),
        "liczba_klas": int(dane[cel].nunique()),
        "sample_id": "Numer w pełnej enumeracji od 1. Brakujące numery odpowiadają lukom.",
        "zapis_luk": "Osobny luki.json, bez nadawania etykiety przypadkom bez decyzji.",
        "test_size": TEST_SIZE,
        "uzasadnienie_podzialu": "Zachowano wcześniejszy podział 50/50. Nowe grupy rozdzielono warstwowo bez przenoszenia wcześniejszych ID.",
        "test_odlozony_do": "Z6",
        "ograniczenie_liczebnosci": (
            f"Pełna enumeracja daje {len(dane)} różnych wejść z decyzją. "
            f"Klasy mają od {min(unikalne_w_klasach)} do {max(unikalne_w_klasach)} unikatowych przypadków."
        ),
        "min_10_niezaleznych_na_klase": min(unikalne_w_klasach) >= 10,
        "znaczenie_niezaleznosci": "Różne wektory pięciu wejść, bez duplikatów. Dane syntetyczne, nie niezależne obserwacje graczy.",
        "liczebnosci_klas": podzial["liczebnosci_klas"],
    }
    dane.to_csv(katalog / "dane.csv", index=False, encoding="utf-8", lineterminator="\n")
    zapisz_json(katalog / "luki.json", luki)
    zapisz_json(katalog / "slownik_danych.json", slownik_danych(baza))
    zapisz_json(katalog / "metadane.json", metadane)
    zapisz_json(katalog / "podzial.json", podzial)
    print(f"Kombinacje: {len(dane) + len(luki)} | etykiety: {len(dane)} | luki: {len(luki)}")
    print(f"Klasy: {dane[cel].nunique()} | trening: {len(podzial['train_ids'])} | test: {len(podzial['test_ids'])}")
    print("Zapisano dane, słownik, raport luk, metadane i podział. Test odłożono do Z6.")


if __name__ == "__main__":
    main()
