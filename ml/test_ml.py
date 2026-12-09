"""Testy Z4. Uruchom: python ml/test_ml.py. Test odłożony pozostaje bez oceny."""
from itertools import product
from math import log2
from pathlib import Path
import json
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.generator import generuj, podziel
from ml.miary import entropia, gini, zysk_informacyjny
from ml.trening import trenuj
from se.silnik import wczytaj_baze, wnioskuj_w_przod, wnioskuj_wstecz


class TestMiary(unittest.TestCase):
    def test_entropie_z_prezentacji(self):
        self.assertAlmostEqual(entropia(3, 3), 1.0)
        self.assertAlmostEqual(entropia(2, 1), 0.9182958340544896)
        self.assertAlmostEqual(entropia(9, 5), 0.9402859586706311)
        self.assertAlmostEqual(entropia(1, 1, 1), log2(3))

    def test_gini_z_prezentacji(self):
        self.assertAlmostEqual(gini(2, 1), 4 / 9)
        self.assertAlmostEqual(gini(3, 3), 0.5)
        self.assertEqual(gini(6, 0), 0.0)

    def test_zysk_podzialu_czystego_i_mieszanego(self):
        self.assertAlmostEqual(zysk_informacyjny([[3, 0], [0, 3]]), 1.0)
        self.assertAlmostEqual(
            zysk_informacyjny([[2, 1], [1, 2]]), 0.08170416594551044
        )

    def test_zysk_wazy_galezie_ich_rozmiarem(self):
        self.assertAlmostEqual(
            zysk_informacyjny([[3, 0], [0, 1]]), entropia(3, 1)
        )
        self.assertEqual(zysk_informacyjny([[2, 2], [1, 1]]), 0.0)

    def test_puste_i_zerowe_liczebnosci(self):
        for miara in (entropia, gini):
            self.assertEqual(miara(), 0.0)
            self.assertEqual(miara(0, 0), 0.0)
            self.assertEqual(miara(0, 7, 0), 0.0)
        self.assertEqual(zysk_informacyjny([]), 0.0)
        self.assertEqual(zysk_informacyjny([[0, 0], [0, 0]]), 0.0)
        self.assertEqual(zysk_informacyjny([[0, 0], [2, 0]]), 0.0)

    def test_odrzucenie_ujemnych_i_niefinitywnych_liczebnosci(self):
        for bledna in (-1, float("nan"), float("inf")):
            for miara in (entropia, gini):
                with self.subTest(miara=miara.__name__, wartosc=bledna):
                    with self.assertRaises(ValueError):
                        miara(2, bledna)
            with self.assertRaises(ValueError):
                zysk_informacyjny([[2, 0], [0, bledna]])

    def test_galezie_musza_opisywac_te_same_klasy(self):
        with self.assertRaises(ValueError):
            zysk_informacyjny([[3, 0], [1]])


class TestGeneratorIPodzial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baza = wczytaj_baze(ROOT / "wiedza" / "moja dziedzina.json")
        cls.wejscia = [
            atr for atr, opis in cls.baza["atrybuty"].items()
            if opis["typ"] != "wniosek"
        ]
        cls.cel = cls.baza["cel"]
        cls.dane, cls.luki = generuj(cls.baza)
        cls.podzial = podziel(cls.dane, cls.wejscia, cls.cel)

    def test_pelna_enumeracja_bez_powtorzen(self):
        domeny = []
        for atr in self.wejscia:
            opis = self.baza["atrybuty"][atr]
            if opis["typ"] == "liczba":
                lo, hi = opis["zakres"]
                domeny.append(range(lo, hi + 1))
            else:
                domeny.append(opis["wartosci"])
        oczekiwane = set(product(*domeny))
        wszystkie = [*self.dane.to_dict("records"), *self.luki]
        kombinacje = {tuple(row[atr] for atr in self.wejscia) for row in wszystkie}
        self.assertEqual(len(wszystkie), 1536)
        self.assertEqual(kombinacje, oczekiwane)
        self.assertEqual(len(kombinacje), len(wszystkie))
        self.assertEqual(
            {row["sample_id"] for row in wszystkie}, set(range(1, 1537))
        )

    def test_liczba_etykiet_klas_i_luk(self):
        self.assertEqual(len(self.dane), 672)
        self.assertEqual(len(self.luki), 864)
        liczebnosci = self.dane[self.cel].value_counts()
        self.assertEqual(len(liczebnosci), 14)
        self.assertEqual(set(liczebnosci.index), set(self.baza["atrybuty"][self.cel]["wartosci"]))
        self.assertEqual(liczebnosci.min(), 24)
        self.assertEqual(liczebnosci.max(), 72)
        self.assertGreaterEqual(liczebnosci.min(), 10)
        self.assertFalse(self.dane.duplicated(self.wejscia).any())
        self.assertEqual(set(self.dane["label_source"]), {"rule_engine"})

    def test_etykiety_i_luki_odpowiadaja_silnikowi(self):
        for row in self.dane.to_dict("records"):
            wejscie = {atr: row[atr] for atr in self.wejscia}
            fakty, _ = wnioskuj_w_przod(self.baza, wejscie)
            self.assertEqual(fakty.get(self.cel), row[self.cel])
        for row in self.luki:
            wejscie = {atr: row[atr] for atr in self.wejscia}
            fakty, _ = wnioskuj_w_przod(self.baza, wejscie)
            self.assertIsNone(fakty.get(self.cel))

    def test_obie_strategie_zgodne_dla_calej_domeny(self):
        for row in [*self.dane.to_dict("records"), *self.luki]:
            self.assertEqual(
                wnioskuj_wstecz(self.baza, self.cel, {}, lambda atr, powod: row[atr]),
                row.get(self.cel),
            )

    def test_rozszerzenie_zachowuje_decyzje_i_pierwotny_holdout(self):
        pierwotna = dict(self.baza, reguly=[
            r for r in self.baza["reguly"] if not r["id"].startswith("U")
        ])
        stare, _ = generuj(pierwotna)
        stary_podzial = podziel(stare, self.wejscia, self.cel)
        rozszerzony = podziel(self.dane, self.wejscia, self.cel,
                            poprzedni_podzial=stary_podzial, poprzednie_dane=stare)
        self.assertEqual(len(stare), 48)
        for czesc in ("train_ids", "test_ids"):
            self.assertTrue(set(stary_podzial[czesc]) <= set(rozszerzony[czesc]))
            self.assertEqual(len(rozszerzony[czesc]), 336)
        zapisany = json.loads((ROOT / "ml" / "podzial.json").read_text(encoding="utf-8"))
        self.assertEqual(rozszerzony, zapisany)
        self.assertTrue(all(k["trening"] >= 10 and k["test"] >= 10
                            for k in zapisany["liczebnosci_klas"].values()))
        self.assertEqual(podziel(self.dane, self.wejscia, self.cel,
                                poprzedni_podzial=rozszerzony, poprzednie_dane=self.dane),
                         rozszerzony)
        zmienione = self.dane.copy()
        zmienione.loc[zmienione.sample_id.eq(stare.iloc[0].sample_id), self.cel] = "Dracthyr"
        with self.assertRaisesRegex(ValueError, "Zmieniono wejścia lub etykiety"):
            podziel(zmienione, self.wejscia, self.cel,
                    poprzedni_podzial=stary_podzial, poprzednie_dane=stare)

    def test_w_danych_nie_ma_wniosku_posredniego(self):
        self.assertEqual(
            set(self.dane.columns),
            {"sample_id", *self.wejscia, self.cel, "label_source"},
        )
        self.assertNotIn("nurt", self.wejscia)

    def test_podzial_ma_rozlaczne_id_i_wszystkie_klasy(self):
        trening = set(self.podzial["train_ids"])
        test = set(self.podzial["test_ids"])
        self.assertFalse(trening & test)
        self.assertEqual(trening | test, set(self.dane["sample_id"]))
        self.assertEqual(len(trening), 336)
        self.assertEqual(len(test), 336)
        self.assertEqual(self.podzial["wejscia"], self.wejscia)
        self.assertEqual(self.podzial["cel"], self.cel)
        # Sprawdzenie reprezentacji klas jest kontrolą podziału, bez predykcji.
        klasa_train = self.dane.loc[
            self.dane["sample_id"].isin(trening), self.cel
        ].value_counts()
        klasa_test = self.dane.loc[
            self.dane["sample_id"].isin(test), self.cel
        ].value_counts()
        pd.testing.assert_series_equal(klasa_train.sort_index(), klasa_test.sort_index())
        self.assertEqual(len(klasa_train), 14)

    def test_generowanie_i_podzial_sa_powtarzalne(self):
        dane, luki = generuj(self.baza)
        pd.testing.assert_frame_equal(dane, self.dane)
        self.assertEqual(luki, self.luki)
        self.assertEqual(
            podziel(dane, self.wejscia, self.cel, seed=42),
            self.podzial,
        )

    def test_powtorzenia_wejsc_trafiaja_do_jednej_czesci(self):
        kopie = self.dane.copy()
        kopie["sample_id"] += 2000
        dane = pd.concat([self.dane, kopie], ignore_index=True)
        podzial = podziel(dane, self.wejscia, self.cel)
        trening = set(podzial["train_ids"])
        test = set(podzial["test_ids"])
        for sample_id in self.dane["sample_id"]:
            self.assertEqual(sample_id in trening, sample_id + 2000 in trening)
            self.assertEqual(sample_id in test, sample_id + 2000 in test)
        self.assertFalse(trening & test)
        self.assertEqual(trening | test, set(dane["sample_id"]))


class TestTreningBezPrzecieku(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baza = wczytaj_baze(ROOT / "wiedza" / "moja dziedzina.json")
        cls.wejscia = [
            atr for atr, opis in cls.baza["atrybuty"].items()
            if opis["typ"] != "wniosek"
        ]
        cls.dane, _ = generuj(cls.baza)
        cls.podzial = podziel(cls.dane, cls.wejscia, cls.baza["cel"])
        cls.model, cls.raport = trenuj(cls.baza, cls.dane, cls.podzial)

    def test_model_uzywa_tylko_cech_wejsciowych_i_treningu(self):
        self.assertEqual(self.raport["cechy"], self.wejscia)
        self.assertEqual(self.raport["train_count"], len(self.podzial["train_ids"]))
        self.assertEqual(
            self.model.named_steps["drzewo"].tree_.n_node_samples[0],
            len(self.podzial["train_ids"]),
        )
        self.assertEqual(
            self.model.named_steps["przygotowanie"].feature_names_in_.tolist(),
            self.wejscia,
        )
        zakazane = {
            "test_accuracy", "accuracy_test", "holdout_accuracy",
            "predykcje_testu", "y_test",
        }
        self.assertFalse(zakazane & set(self.raport))

    def test_zmiany_holdoutu_nie_zmieniaja_uczenia(self):
        # Syntetyczna zmiana odłożonych wierszy sprawdza izolację uczenia.
        # Nie wykonujemy na tych wierszach predict ani nie liczymy metryk.
        zmienione = self.dane.copy()
        odlozone = zmienione["sample_id"].isin(self.podzial["test_ids"])
        for atr in self.wejscia:
            wartosc = 999 if self.baza["atrybuty"][atr]["typ"] == "liczba" else "TYLKO_HOLDOUT"
            zmienione.loc[odlozone, atr] = wartosc
        zmienione.loc[odlozone, self.baza["cel"]] = "TYLKO_HOLDOUT"
        model, raport = trenuj(self.baza, zmienione, self.podzial)
        self.assertEqual(raport["cechy_po_kodowaniu"], self.raport["cechy_po_kodowaniu"])
        for pole in ("children_left", "children_right", "feature", "threshold", "value"):
            np.testing.assert_array_equal(
                getattr(model.named_steps["drzewo"].tree_, pole),
                getattr(self.model.named_steps["drzewo"].tree_, pole),
            )
        oryginalny = self.model.named_steps["przygotowanie"].named_transformers_["wybory"]
        zmieniony = model.named_steps["przygotowanie"].named_transformers_["wybory"]
        for przed, po in zip(oryginalny.categories_, zmieniony.categories_):
            np.testing.assert_array_equal(przed, po)

    def test_one_hot_obsluguje_nowa_kategorie_syntetyczna(self):
        syntetyczne = pd.DataFrame([{
            atr: 1 if self.baza["atrybuty"][atr]["typ"] == "liczba" else "NOWA_KATEGORIA_TESTOWA"
            for atr in self.wejscia
        }])
        predykcja = self.model.predict(syntetyczne)
        self.assertEqual(len(predykcja), 1)
        self.assertIn(predykcja[0], self.model.named_steps["drzewo"].classes_)


if __name__ == "__main__":
    unittest.main(verbosity=2)
