"""Interfejs systemu ekspertowego. Uruchom: python -m streamlit run app.py."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "se"))
from silnik import coto, wczytaj_baze, wnioskuj_w_przod, wyjasnij_jak  # noqa: E402
from weryfikacja import weryfikuj  # noqa: E402

PLIK_BAZY = Path(__file__).parent / "wiedza" / "moja dziedzina.json"
baza = wczytaj_baze(PLIK_BAZY)

st.set_page_config(page_title=baza["nazwa"], layout="wide")
st.title(baza["nazwa"])

with st.sidebar:
    st.header("Weryfikacja bazy wiedzy")
    raport = weryfikuj(baza)
    if not raport:
        st.success("Nie wykryto problemów.")
    for poziom, komunikat in raport:
        (st.error if poziom == "BŁĄD" else st.warning)(komunikat)

with st.form("konsultacja"):
    fakty = {}
    for nazwa, opis in baza["atrybuty"].items():
        if opis["typ"] == "liczba":
            lo, hi = opis.get("zakres", [-100, 100])
            fakty[nazwa] = st.slider(opis["pytanie"], lo, hi, (lo + hi) // 2, key=nazwa)
        elif opis["typ"] == "wybor":
            fakty[nazwa] = st.radio(
                opis["pytanie"], opis["wartosci"], horizontal=True, key=nazwa
            )
    wyslano = st.form_submit_button("Doradź")

if wyslano:
    wynik, slad = wnioskuj_w_przod(baza, fakty)
    cel = wynik.get(baza["cel"])
    if cel is None:
        st.error("Brak pasującej reguły dla podanych danych. System nie ustalił rasy.")
    else:
        st.success(f"Polecam: {cel}")
        opis = coto(baza, slad)
        if opis:
            st.info(opis)
    with st.expander("Jak do tego doszedłem?"):
        for krok in wyjasnij_jak(baza, slad):
            st.text(krok)
