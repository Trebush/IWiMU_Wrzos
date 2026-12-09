"""Entropia, indeks Giniego i zysk informacyjny z ćwiczenia Z4."""
from math import isfinite, log2


def _suma_liczebnosci(liczebnosci):
    if any(not isfinite(c) or c < 0 for c in liczebnosci):
        raise ValueError("Liczebności muszą być skończonymi liczbami nieujemnymi.")
    suma = sum(liczebnosci)
    if not isfinite(suma):
        raise ValueError("Suma liczebności musi być skończona.")
    return suma


def entropia(*liczebnosci):
    """Entropia w bitach. Dla pustego zbioru i zerowych liczebności zwraca 0."""
    n = _suma_liczebnosci(liczebnosci)
    if n == 0:
        return 0.0
    return sum(-(c / n) * log2(c / n) for c in liczebnosci if c > 0)


def gini(*liczebnosci):
    """Indeks Giniego. Dla pustego zbioru i zerowych liczebności zwraca 0."""
    n = _suma_liczebnosci(liczebnosci)
    if n == 0:
        return 0.0
    return 1.0 - sum((c / n) ** 2 for c in liczebnosci)


def zysk_informacyjny(galezie):
    """Spadek entropii po podziale. Każda gałąź podaje te same klasy w tej samej kolejności."""
    galezie = [tuple(galaz) for galaz in galezie]
    if len({len(galaz) for galaz in galezie}) > 1:
        raise ValueError("Każda gałąź musi podawać liczebności tych samych klas.")
    rozmiary = [_suma_liczebnosci(galaz) for galaz in galezie]
    n = _suma_liczebnosci(rozmiary)
    if n == 0:
        return 0.0
    przed = [sum(klasa) for klasa in zip(*galezie)]
    po = sum(
        (rozmiar / n) * entropia(*galaz)
        for galaz, rozmiar in zip(galezie, rozmiary)
    )
    return entropia(*przed) - po


def main():
    print(f"H(3, 3) = {entropia(3, 3):.6f} bit")
    print(f"H(2, 1) = {entropia(2, 1):.6f} bit")
    print(f"H(9, 5) = {entropia(9, 5):.6f} bit")
    print(f"G(2, 1) = {gini(2, 1):.6f}")
    print(f"Zysk podziału czystego = {zysk_informacyjny([[3, 0], [0, 3]]):.6f} bit")
    print(f"Zysk podziału mieszanego = {zysk_informacyjny([[2, 1], [1, 2]]):.6f} bit")


if __name__ == "__main__":
    main()
