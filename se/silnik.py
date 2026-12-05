"""Silnik regułowy z wnioskowaniem w przód i wstecz."""
import json
import math
import operator
from pathlib import Path

OPERATORY = {
    "==": operator.eq, "!=": operator.ne,
    ">": operator.gt, ">=": operator.ge,
    "<": operator.lt, "<=": operator.le,
}


def wczytaj_baze(sciezka):
    return json.loads(Path(sciezka).read_text(encoding="utf-8"))


def warunek_spelniony(warunek, fakty):
    """warunek to lista [atrybut, operator, wartość], np. ["temperatura", ">", 22]."""
    atrybut, op, wartosc = warunek
    return atrybut in fakty and fakty[atrybut] is not None and OPERATORY[op](fakty[atrybut], wartosc)


def regula_spelniona(regula, fakty):
    return all(warunek_spelniony(warunek, fakty) for warunek in regula["jesli"])


def wnioskuj_w_przod(baza, fakty):
    """Zwraca (fakty po wnioskowaniu, lista id odpalonych reguł)."""
    fakty = dict(fakty)
    slad = []
    zmiana = True
    while zmiana:
        zmiana = False
        for regula in baza["reguly"]:
            atrybut, wartosc = regula["to"]
            if atrybut not in fakty and regula_spelniona(regula, fakty):
                fakty[atrybut] = wartosc
                slad.append(regula["id"])
                zmiana = True
    return fakty, slad


def wnioskuj_wstecz(baza, cel, fakty, zapytaj, slad=None, powod=None):
    """Ustala wartość atrybutu `cel`. Brakujące dane pobiera funkcją zapytaj(atrybut, powod)."""
    if slad is None:
        slad = []
    if cel in fakty:                                   # już wiemy — nie pytamy drugi raz
        return fakty[cel]
    if cel not in baza["atrybuty"]:
        raise ValueError(f"Niezadeklarowany atrybut: {cel}")

    reguly = [r for r in baza["reguly"] if r["to"][0] == cel]

    # Wniosek bez reguł to luka w bazie: nie pytamy użytkownika o gotową decyzję.
    if not reguly and baza["atrybuty"][cel]["typ"] == "wniosek":
        fakty[cel] = None
        return None

    if not reguly:
        fakty[cel] = zapytaj(cel, powod)
        return fakty[cel]

    for regula in reguly:
        spelniona = True
        for warunek in regula["jesli"]:
            atrybut = warunek[0]
            wnioskuj_wstecz(baza, atrybut, fakty, zapytaj, slad, regula)
            if not warunek_spelniony(warunek, fakty):
                spelniona = False
                break
        if spelniona:
            fakty[cel] = regula["to"][1]
            slad.append(regula["id"])
            return fakty[cel]

    fakty[cel] = None
    return None


def opisz_regule(regula):
    """Zapisuje przesłanki i wniosek reguły w czytelnej postaci."""
    warunki = " ORAZ ".join(
        f"{atrybut} {op} {wartosc!r}"
        for atrybut, op, wartosc in regula["jesli"]
    )
    atrybut, wartosc = regula["to"]
    return f"{regula['id']}: JEŚLI {warunki} TO {atrybut} = {wartosc!r}"


def wyjasnij_jak(baza, slad):
    """Zwraca numerowane kroki rzeczywistego śladu wraz z metaforami."""
    po_id = {regula["id"]: regula for regula in baza["reguly"]}
    kroki = []
    for nr, id_reguly in enumerate(slad, start=1):
        regula = po_id[id_reguly]
        kroki.append(
            f"{nr}. {opisz_regule(regula)}\n"
            f"   → {regula.get('metafora', 'Brak opisu reguły.')}"
        )
    return kroki


def coto(baza, slad):
    """Zwraca ostatni dostępny opis decyzji w śladzie albo pusty tekst."""
    po_id = {regula["id"]: regula for regula in baza["reguly"]}
    for id_reguly in reversed(slad):
        opis = po_id[id_reguly].get("coto")
        if opis:
            return opis
    return ""


def zapytaj_konsola(baza):
    """Pytanie w konsoli. Sprawdza odpowiedź, bo literówka („Tak”, „popoludnie”) dałaby ciche None."""
    def zapytaj(atrybut, powod):
        opis = baza["atrybuty"].get(atrybut, {})
        podpowiedz = f" ({'/'.join(opis['wartosci'])})" if "wartosci" in opis else ""
        minimum, maksimum = opis.get("zakres", (opis.get("min"), opis.get("max")))
        while True:
            odp = input(
                f"{opis.get('pytanie', atrybut)}{podpowiedz} (? = dlaczego pytam) "
            ).strip()
            if odp == "?":
                if powod is None:
                    print(f"Pytam, aby ustalić wartość atrybutu {atrybut!r} potrzebną do konsultacji.")
                else:
                    print("Pytam, bo sprawdzam regułę:", opisz_regule(powod))
                    if powod.get("metafora"):
                        print("   →", powod["metafora"])
                continue
            if opis.get("typ") == "liczba":
                try:
                    liczba = float(odp.replace(",", "."))
                except ValueError:
                    print("   Podaj liczbę.")
                    continue
                if not math.isfinite(liczba):
                    print("   Podaj skończoną liczbę.")
                    continue
                if minimum is not None and liczba < minimum:
                    print(f"   Minimalna wartość: {minimum}.")
                    continue
                if maksimum is not None and liczba > maksimum:
                    print(f"   Maksymalna wartość: {maksimum}.")
                    continue
                return liczba
            if "wartosci" in opis and odp not in opis["wartosci"]:
                print("   Dozwolone:", ", ".join(opis["wartosci"]))
                continue
            return odp
    return zapytaj


if __name__ == "__main__":
    PLIK_BAZY = Path(__file__).parent.parent / "wiedza" / "moja dziedzina.json"
    FAKTY = {
        "frakcja": "Przymierze",
        "klimat": "Klasyczne fantasy",
        "motyw": "Miasta",
        "preferencja": "Królestwo i rycerstwo",
    }

    baza = wczytaj_baze(PLIK_BAZY)
    cel = baza["cel"]

    print("=== Wnioskowanie w przód ===")
    fakty, slad = wnioskuj_w_przod(baza, FAKTY)
    print("Wynik:", fakty.get(cel), "| reguły:", " -> ".join(slad))
    print("Jak do tego doszedłem?")
    for krok in wyjasnij_jak(baza, slad):
        print(krok)
    if coto(baza, slad):
        print("Co to jest?", coto(baza, slad))

    print("\n=== Wnioskowanie wstecz ===")
    slad = []
    print("Polecam:", wnioskuj_wstecz(baza, cel, {}, zapytaj_konsola(baza), slad))
    print("Reguły:", " -> ".join(slad))
    print("Jak do tego doszedłem?")
    for krok in wyjasnij_jak(baza, slad):
        print(krok)
    if coto(baza, slad):
        print("Co to jest?", coto(baza, slad))
