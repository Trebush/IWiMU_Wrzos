## Konsultacja wstecz

Skrócony zapis uruchomienia `python se/silnik.py`. Po strzałkach podano odpowiedzi, a listy opcji pominięto.

```text
=== Wnioskowanie wstecz ===
Którą frakcję wybierasz? → Przymierze
Jaki klimat świata bardziej Ci odpowiada? → ?
Pytam, bo sprawdzam regułę: P1: JEŚLI frakcja == 'Przymierze' ORAZ klimat == 'Klasyczne fantasy' TO nurt = 'Tradycyjny'
Jaki klimat świata bardziej Ci odpowiada? → Nietypowe pochodzenie
Ile form rasowych postaci chcesz mieć? → 2
Co jest dla Ciebie najciekawsze w rasie? → Wilkołak
Polecam: Worgen
Reguły: P2 -> R7
Co to jest? Worgen: postać ludzka i wilkołacza.
```

Silnik najpierw pobrał frakcję i sprawdzał klimat w regule P1. Odpowiedź `?` pokazała tę aktualnie sprawdzaną regułę. Odpowiedź „Nietypowe pochodzenie” spowodowała odrzucenie P1 i ustalenie nurtu regułą P2. Reguła R7 wymaga liczby form i preferencji, więc pytanie o motyw zostało pominięte. Zapisane odpowiedzi służyły kolejnym regułom bez powtarzania pytań.

## Strategia rozwiązywania konfliktów

Priorytet wynika z kolejności reguł w bazie JSON. Wnioskowanie w przód zapisuje wniosek pierwszej reguły, której przesłanki są znane i spełnione podczas przeglądu, a kolejne reguły nie nadpisują ustalonej wartości. Wnioskowanie wstecz wybiera pierwszą regułę, której przesłanki uda się potwierdzić rekurencyjnie.

Reguły R1 (Człowiek) i R2 (Gnom) w bazie źródłowej wymagają różnych preferencji. Aby sprawdzić konflikt, w kopii bazy w pamięci nadano R2 takie same przesłanki jak R1. Przy kolejności R1, R2 oba tryby wskazały Człowieka, a przy kolejności R2, R1 wskazały Gnoma. Przykład pokazuje wpływ kolejności konkurujących reguł na wynik.

## Uwagi i ograniczenia bazy Z3

Weryfikator dla `wiedza/moja dziedzina.json` zwraca 0 błędów i 0 uwag. Wszystkie zadeklarowane wejścia oraz wartości wyborów występują w regułach. Weryfikacja obejmuje deklaracje, dziedziny wartości, duplikaty, sprzeczności, pochłanianie i obecność reguły dla celu.

Baza obejmuje wybrane ścieżki preferencji. Spośród 1536 kombinacji wyborów i liczby form równej 1 lub 2 decyzję uzyskano dla 48, a dla 1488 wynikiem był brak dopasowania. Przykładowo Horda i klimat „Klasyczne fantasy” nie pozwalają ustalić nurtu. Aplikacja wyświetla wtedy jawny komunikat o braku pasującej reguły.

Weryfikator nie wykrywa nakładających się przedziałów liczbowych, cykli ani wszystkich luk pokrycia. Obecność reguły ustalającej cel jest sprawdzana strukturalnie. Trafność zaleceń wymaga osobnej walidacji wiedzy. Reguły liczby form rozróżniają 1 i 2, a wartość ułamkowa z zakresu, np. 1,5, może prowadzić do braku decyzji.

Pliki kawowe służą testom weryfikatora. `wiedza/kawa_z_bledami.json` jest kopią dostarczonego przykładu. Kontrolną `wiedza/kawa.json` odtworzono przez usunięcie dopisanych wadliwych reguł i nieużywanego wieku oraz przywrócenie R6 dla wieczoru.
