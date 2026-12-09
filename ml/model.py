import json
from pathlib import Path

import joblib

FOLDER = Path(__file__).resolve().parent


def main():
    plik_modelu = FOLDER / "model.joblib"
    plik_klas = FOLDER / "klasy.json"
    plik_wyboru = FOLDER / "model_info.json"

    for plik in [plik_modelu, plik_klas, plik_wyboru]:
        if not plik.exists():
            raise FileNotFoundError(
                f"Brakuje pliku: {plik.name}"
            )

    model = joblib.load(plik_modelu)

    klasy = json.loads(
        plik_klas.read_text(encoding="utf-8")
    )["klasy"]

    wybor = json.loads(
        plik_wyboru.read_text(encoding="utf-8")
    )

    if klasy != list(model.classes_):
        raise ValueError("Niezgodność listy klas")

    drzewo = model.named_steps["drzewo"]

    print("=== ZAMROŻONY MODEL Z5 ===")

    print("Model: DecisionTreeClassifier")
    print("max_depth:", drzewo.max_depth)
    print("min_samples_leaf:", drzewo.min_samples_leaf)
    print("Głębokość:", drzewo.get_depth())
    print("Liczba liści:", drzewo.get_n_leaves())

    print("\n=== KLASY ===")
    for klasa in klasy:
        print("-", klasa)

    print("\n=== WALIDACJA ===")
    print(
        "Macro-F1 CV:",
        wybor.get(
            "f1_macro_cv_srednia",
            wybor.get("f1_macro_cv")
        )
    )

    print("\nModel poprawnie zapisany.")


if __name__ == "__main__":
    main()

