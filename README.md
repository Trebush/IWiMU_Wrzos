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

W Z4 dodano na końcu bazy 16 reguł uzupełniających U1–U16. Jeśli reguły R1–R16 nie dopasują pełnej ścieżki, o rasie decydują frakcja i szczegółowa preferencja. U5–U8 zachowują także warunek liczby form z R5–R8. Klimat i motyw mają wtedy mniejszy priorytet. Jest to jawne rozszerzenie polityki rekomendacji. Wszystkie wcześniejsze 48 decyzji zachowano, a reguły szczegółowe nadal dostarczają dokładniejszych wyjaśnień.

## Uwagi i ograniczenia bazy Z3

Weryfikator dla `wiedza/moja dziedzina.json` po rozszerzeniu Z4 zwraca 0 błędów i 16 uwag o pochłanianiu R1–R16 przez odpowiednie U1–U16. Reguła szczegółowa i jej szersze uzupełnienie mają ten sam wniosek. Zachowano obie, aby pełne dopasowanie nadal miało wcześniejszy identyfikator i wyjaśnienie. Weryfikacja obejmuje deklaracje, dziedziny wartości, duplikaty, sprzeczności, pochłanianie i obecność reguły dla celu.

Baza obejmuje wybrane ścieżki preferencji. Spośród 1536 kombinacji wyborów i liczby form równej 1 lub 2 decyzję uzyskano dla 672, a dla 864 wynikiem był brak dopasowania. Przykładem luki jest Horda z preferencją „Królestwo i rycerstwo”. Brak pasującego nurtu sam w sobie nie wyklucza teraz wyniku z reguły U. Aplikacja jawnie informuje, gdy żadna reguła nie ustala rasy.

Weryfikator nie wykrywa nakładających się przedziałów liczbowych, cykli ani wszystkich luk pokrycia. Obecność reguły ustalającej cel jest sprawdzana strukturalnie. Trafność zaleceń wymaga osobnej walidacji wiedzy. Reguły liczby form rozróżniają 1 i 2, a wartość ułamkowa z zakresu, np. 1,5, może prowadzić do braku decyzji.

Plik `wiedza/kawa_z_bledami.json` służy wyłącznie testom weryfikatora. Dane i model Z4 powstają z własnej bazy WoW.

## Dane i podział Z4

Generator wylicza wszystkie 1536 kombinacji wejść bazy WoW, przy liczbie form równej 1 lub 2. Zapisuje 672 unikatowe przypadki z decyzją w `ml/dane.csv`, a 864 kombinacje bez decyzji w `ml/luki.json`. Etykiety pochodzą z silnika (`label_source=rule_engine`), szum wynosi 0. Słownik kolumn znajduje się w `ml/slownik_danych.json`, a metadane w `ml/metadane.json`.

Podział w `ml/podzial.json` jest warstwowy względem rasy i grupowany według identycznych wartości wszystkich pięciu wejść. Przy `random_state=42` i `test_size=0.5` obie części mają po 336 wierszy i wszystkie 14 ras. Zachowano wcześniejsze 24 ID treningowe i 24 ID testowe, a 624 nowe grupy rozdzielono po 312. Pole `pierwotny_podzial` zapisuje dawne ID. Ponowne uruchomienie generatora zachowuje przydziały i sprawdza niezmienność wcześniejszych wejść oraz etykiet. Identyczne wejścia trafiają w całości do jednej części.

Każda rasa ma co najmniej 10 różnych przypadków, a każda część podziału co najmniej 12 na rasę. Liczebności i unikatowe wejścia są równe, ponieważ CSV nie zawiera duplikatów.

| Rasy | Każda rasa ogółem | Trening | Test |
| --- | ---: | ---: | ---: |
| Draenei, Worgen | 24 | 12 | 12 |
| Człowiek, Gnom, Goblin, Krasnolud, Krwawy Elf, Nieumarły, Nocny Elf, Ork, Tauren, Troll | 48 | 24 | 24 |
| Dracthyr, Pandaren | 72 | 36 | 36 |

Do X trafiają wyłącznie frakcja, klimat, motyw, preferencja i liczba form. Nurt jest wnioskiem pośrednim, rasa etykietą, a sample_id i label_source metadanymi. Pipeline dopasowuje OneHotEncoder oraz drzewo wyłącznie do treningu. Test pozostaje odłożony do Z6 i nie obliczono na nim predykcji ani metryk.

## Trzy porównania drzewa z regułami eksperta

Poniższe przykłady należą do zbioru treningowego. Pełne ścieżki zapisano w `ml/wyniki_treningu.json` i `ml/drzewo.txt`.

1. Dla sample_id=2 reguły P1 → R1 dają Człowieka. Drzewo sprawdza `preferencja_Królestwo i rycerstwo > 0.50` i wskazuje Człowieka w czystym liściu z 24 przypadkami. Zgodność wyniku nie oznacza odtworzenia wszystkich przesłanek R1, która uwzględnia także frakcję, nurt i motyw.
2. Dla sample_id=16 ślad P1 → U8 daje Dracthyra przy Przymierzu, preferencji „Smok” i dwóch formach. P1 ustala nurt tradycyjny, lecz U8 nie wymaga nurtu. Drzewo sprawdza kolejno wskaźniki „Królestwo i rycerstwo”, „Sprytne wynalazki”, „Nocne lasy” i „Szacunek do przodków”, wszystkie ≤ 0,5. Wspólny liść zawiera 240 przypadków i 10 klas. Dracthyr oraz Pandaren mają po 36 przykładów. Remis rozstrzyga porządek classes_, dając Dracthyra. Wynik jest zgodny, ale liść pozostaje nieczysty.
3. Dla sample_id=3 reguły P1 → R2 dają Gnoma, a drzewo Dracthyra. Przykład trafia do tego samego wspólnego liścia co ID 16. Ograniczenie max_depth=4 pozostawia w nim wiele ras i prowadzi do rozbieżności.

## Ograniczenia Z4

Po dodaniu U1–U16 każda klasa ma 24–72 różne wektory pięciu wejść, co spełnia próg co najmniej 10 przypadków na klasę przy przyjętej w zadaniu definicji przypadku jako unikatowego zestawu wejść. Są to dane syntetyczne. Różne kombinacje dzielą reguły i nie stanowią niezależnych obserwacji graczy. Klimat i motyw nie zmieniają wyniku reguł U. Zera luk nie wymagano, a 864 kombinacje bez decyzji pozostają poza uczeniem.

Drzewo CART z kryterium Gini, głębokością 4 i 5 liśćmi uzyskało zgodność 132/336 (39,29%) na treningu. To wynik dopasowania na danych użytych do uczenia. Model jest zbyt płytki, aby rozróżnić wszystkie 14 klas. Większy zbiór spełnia wymóg liczebności, ale sam nie usuwa ograniczenia głębokości. Zbiór testowy pozostaje zamknięty do Z6.

Etykiety nadał system regułowy, dlatego porównanie mierzy odtwarzanie jego decyzji. Ocena trafności zaleceń WoW wymaga niezależnych etykiet eksperta. Wykres wyuczonego drzewa znajduje się w `ml/drzewo.png`.

## Uzasadnienie wyboru

Do strojenia modelu zastosowano GridSearchCV oraz pięciokrotną walidację krzyżową StratifiedGroupKFold. Spośród 21 konfiguracji wybrano drzewo z parametrami max_depth=None oraz min_samples_leaf=1, ponieważ uzyskało najwyższą wartość macro-F1 = 1,0000. Płytsze drzewa osiągały gorsze wyniki, co wskazywało na niedouczenie. Wybrany model ma rzeczywistą głębokość 14 i 15 liści. 
