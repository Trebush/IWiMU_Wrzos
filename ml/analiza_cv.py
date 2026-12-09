from pathlib import Path
import pandas as pd

FOLDER = Path(__file__).resolve().parent


def main():
    plik = FOLDER / "wyniki_cv.csv"

    if not plik.exists():
        raise FileNotFoundError(
            "Brak wyniki_cv.csv. Uruchom najpierw strojenie.py"
        )

    wyniki = pd.read_csv(plik, encoding="utf-8-sig")

    wyniki["roznica"] = (
        wyniki["f1_macro_trening"]
        - wyniki["f1_macro_cv_srednia"]
    )

    wyniki["CV_srednia_sd"] = wyniki.apply(
        lambda w: (
            f"{w['f1_macro_cv_srednia']:.4f} "
            f"+/- {w['f1_macro_cv_sd']:.4f}"
        ),
        axis=1
    )

    print("\n=== WSZYSTKIE KONFIGURACJE DRZEWA ===")

    kolumny = [
        "max_depth",
        "min_samples_leaf",
        "f1_macro_trening",
        "CV_srednia_sd",
        "roznica"
    ]

    print(wyniki[kolumny].to_string(index=False))

    ranking = wyniki.sort_values(
        by=["f1_macro_cv_srednia", "f1_macro_cv_sd"],
        ascending=[False, True]
    )

    najlepszy = ranking.iloc[0]

    print("\n=== NAJLEPSZY WYNIK ===")
    print("Głębokość:", najlepszy["max_depth"])
    print("Min. próbek w liściu:",
          najlepszy["min_samples_leaf"])
    print("Macro-F1 trening:",
          round(najlepszy["f1_macro_trening"], 4))
    print("Macro-F1 CV:",
          round(najlepszy["f1_macro_cv_srednia"], 4))
    print("Odchylenie standardowe:",
          round(najlepszy["f1_macro_cv_sd"], 4))

    print("\n=== PODSUMOWANIE ===")
    print("Liczba konfiguracji:", len(wyniki))
    print("Najwyższe macro-F1:",
          round(wyniki["f1_macro_cv_srednia"].max(), 4))


if __name__ == "__main__":
    main()

