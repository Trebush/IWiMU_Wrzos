"""Testy formularza Streamlit. Uruchom: python -m unittest test_app -v."""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


PLIK_APLIKACJI = Path(__file__).parent / "app.py"


class TestAplikacji(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(PLIK_APLIKACJI), default_timeout=15).run()
        self.assertEqual(len(self.app.exception), 0)

    def test_formularz_z_json_i_brak_wyniku_przed_wyslaniem(self):
        self.assertEqual(len(self.app.radio), 4)
        self.assertEqual(len(self.app.slider), 1)
        self.assertEqual(self.app.slider(key="liczba_form_rasowych").min, 1)
        self.assertEqual(self.app.slider(key="liczba_form_rasowych").max, 2)
        self.assertFalse(any(s.value.startswith("Polecam:") for s in self.app.success))
        self.assertEqual(len(self.app.info), 0)
        self.assertEqual(len(self.app.sidebar.error), 0)
        # Reguły uzupełniające zawierają mniej przesłanek przy tym samym wniosku.
        self.assertEqual(len(self.app.sidebar.warning), 16)
        self.assertTrue(all("pochłaniana" in w.value for w in self.app.sidebar.warning))

    def test_czlowiek_z_danych_domyslnych(self):
        self.app.button[0].click().run()
        self.assertEqual(len(self.app.exception), 0)
        self.assertIn("Polecam: Człowiek", [s.value for s in self.app.success])
        self.assertEqual(
            self.app.info[0].value, "Człowiek: klasyczne fantasy, królestwa i rycerstwo."
        )
        self.assertEqual(self.app.expander[0].label, "Jak do tego doszedłem?")
        kroki = "\n".join(t.value for t in self.app.text)
        self.assertIn("P1:", kroki)
        self.assertIn("R1:", kroki)

    def test_worgen_z_opisem_i_sciezka(self):
        self.app.radio(key="klimat").set_value("Nietypowe pochodzenie")
        self.app.radio(key="preferencja").set_value("Wilkołak")
        self.app.slider(key="liczba_form_rasowych").set_value(2)
        self.app.button[0].click().run()
        self.assertEqual(len(self.app.exception), 0)
        self.assertIn("Polecam: Worgen", [s.value for s in self.app.success])
        self.assertEqual(self.app.info[0].value, "Worgen: postać ludzka i wilkołacza.")
        kroki = "\n".join(t.value for t in self.app.text)
        self.assertIn("P2:", kroki)
        self.assertIn("R7:", kroki)
        self.assertIn("Worgeni mogą przybierać ludzką i wilczą postać.", kroki)

    def test_brak_reguly_po_zmianie_danych(self):
        self.app.button[0].click().run()
        self.app.radio(key="frakcja").set_value("Horda")
        self.app.button[0].click().run()
        self.assertEqual(len(self.app.exception), 0)
        self.assertEqual(
            self.app.error[0].value,
            "Brak pasującej reguły dla podanych danych. System nie ustalił rasy.",
        )
        self.assertFalse(any(s.value.startswith("Polecam:") for s in self.app.success))
        self.assertEqual(len(self.app.info), 0)


if __name__ == "__main__":
    unittest.main()
