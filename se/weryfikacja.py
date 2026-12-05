"""Weryfikacja spójności bazy wiedzy z laboratorium Z3.

Uruchom: python se/weryfikacja.py "wiedza/moja dziedzina.json"
"""
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

if __package__:
    from .silnik import OPERATORY, wczytaj_baze
else:
    from silnik import OPERATORY, wczytaj_baze


def weryfikuj(baza):
    """Zwraca listę (poziom, komunikat), gdzie poziom to BŁĄD lub UWAGA.

    Funkcja zakłada strukturę JSON sprawdzoną narzędziem sprawdz_format.py.
    Wykrywa anomalie strukturalne. Nie ocenia trafności wiedzy dziedzinowej.
    """
    raport = []
    atrybuty = baza["atrybuty"]
    reguly = baza["reguly"]

    # Test 1. Każda reguła powinna mieć unikatowy identyfikator.
    liczby_id = Counter(regula["id"] for regula in reguly)
    for identyfikator, liczba in sorted(liczby_id.items()):
        if liczba > 1:
            raport.append(("BŁĄD", f"Powtórzony identyfikator reguły {identyfikator}"))

    uzyte_atrybuty = set()
    uzyte_wartosci = set()
    wytwarzane = {tuple(regula["to"]) for regula in reguly}

    for regula in reguly:
        for atrybut, operator, wartosc in regula["jesli"]:
            uzyte_atrybuty.add(atrybut)
            uzyte_wartosci.add((atrybut, wartosc))
            opis = atrybuty.get(atrybut, {})

            # Test 2. Deklaracje atrybutów i dozwolone operatory.
            if atrybut not in atrybuty:
                raport.append(("BŁĄD", f"{regula['id']}: niezadeklarowany atrybut '{atrybut}'"))
            if operator not in OPERATORY:
                raport.append(("BŁĄD", f"{regula['id']}: nieznany operator '{operator}'"))

            # Test 3. Porównywane wartości muszą należeć do dziedziny.
            if operator in ("==", "!=") and "wartosci" in opis and wartosc not in opis["wartosci"]:
                raport.append(("BŁĄD", f"{regula['id']}: wartość {wartosc!r} spoza dziedziny '{atrybut}'"))

            # Test 5. Wniosek pośredni musi być wytwarzany przez reguły.
            if operator == "==" and opis.get("typ") == "wniosek" and (atrybut, wartosc) not in wytwarzane:
                raport.append(("BŁĄD", f"{regula['id']}: warunek {atrybut} == {wartosc!r} nigdy niespełniony"))

    # Test 4. Wejścia i wartości wyborów niewykorzystywane przez reguły.
    for atrybut, opis in atrybuty.items():
        if opis["typ"] != "wniosek" and atrybut not in uzyte_atrybuty:
            raport.append(("UWAGA", f"Atrybut '{atrybut}' nie jest używany w żadnej regule"))
        if opis["typ"] == "wybor":
            for wartosc in opis["wartosci"]:
                if (atrybut, wartosc) not in uzyte_wartosci:
                    raport.append(("UWAGA", f"Wartość {wartosc!r} atrybutu '{atrybut}' nieużywana"))

    # Test 6. Porównanie par uwzględnia zbiory przesłanek i atrybut wniosku.
    for pierwsza, druga in combinations(reguly, 2):
        warunki_a = {tuple(warunek) for warunek in pierwsza["jesli"]}
        warunki_b = {tuple(warunek) for warunek in druga["jesli"]}
        if warunki_a == warunki_b:
            if pierwsza["to"] == druga["to"]:
                raport.append(("UWAGA", f"{pierwsza['id']} i {druga['id']} są identyczne (duplikat)"))
            elif pierwsza["to"][0] == druga["to"][0]:
                raport.append(("BŁĄD", f"{pierwsza['id']} i {druga['id']} są sprzeczne: te same warunki"))
        elif pierwsza["to"] == druga["to"]:
            if warunki_a < warunki_b:
                raport.append(("UWAGA", f"{druga['id']} jest pochłaniana przez {pierwsza['id']} (zbędna)"))
            elif warunki_b < warunki_a:
                raport.append(("UWAGA", f"{pierwsza['id']} jest pochłaniana przez {druga['id']} (zbędna)"))

    # Test 7. Cel główny musi wystąpić jako wniosek przynajmniej jednej reguły.
    if not any(regula["to"][0] == baza["cel"] for regula in reguly):
        raport.append(("BŁĄD", f"Cel '{baza['cel']}' nie jest wnioskiem żadnej reguły"))

    return raport


def main():
    plik = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        Path(__file__).parent.parent / "wiedza" / "moja dziedzina.json"
    )
    try:
        wyniki = weryfikuj(wczytaj_baze(plik))
    except (OSError, json.JSONDecodeError) as blad:
        print(f"[BŁĄD] Nie można wczytać bazy: {blad}")
        return 2
    if not wyniki:
        print("Baza wiedzy nie zawiera wykrytych problemów.")
    for poziom, komunikat in wyniki:
        print(f"[{poziom}] {komunikat}")
    bledy = sum(poziom == "BŁĄD" for poziom, _ in wyniki)
    print(f"\nZnaleziono: {len(wyniki)} (błędy: {bledy}, uwagi: {len(wyniki) - bledy})")
    return int(bledy > 0)


if __name__ == "__main__":
    sys.exit(main())
