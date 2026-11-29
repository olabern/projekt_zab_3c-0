# Część 3c – scenariusz MNAR i analiza punktu krytycznego (tipping point)

Zbiór `ka02`: n = 805, braki w `y_t2` = 227 (28,2%): TRT=1 85 z 380 (22,4%), TRT=2 142 z 425 (33,4%).
Parametr testowany: różnica LS-means zmiany CHG = Y_T2 − Y_T1 między TRT=1 i TRT=2 w modelu
`chg = β0 + β1·TRT + β2·Y_T1 + ε` (równa β1). Wszystkie wyniki: m = 500 imputacji, ziarno 2012.

## 1. Idea metody
Przy MAR zakładamy, że po uwzględnieniu zmiennych modelu imputacyjnego osoby z brakiem wyglądają tak samo jak obserwowane.
Tego założenia nie da się sprawdzić na danych, dlatego badamy jego wpływ: do wartości **uzupełnionych** `y_t2` dodajemy stałe przesunięcie δ
(*delta-adjustment*, model mieszanin wzorców). δ = 0 oznacza MAR. Wartości obserwowane nie są zmieniane.
Dla δ < 0 w TRT=1 brakujący pacjenci leczeni mają gorsze wyniki, niż przewiduje MAR, czyli pesymizm wobec efektu leczenia.
**Punkt krytyczny** δ\* to wartość, przy której p-value różnicy grup przekracza 0,05 i decyzja weryfikacyjna zmienia się z „istotny” na „nieistotny”.

## 2. Specyfikacja modelu imputacyjnego (silnik z części 3b)
`y_t2 = α0 + α1·1{TRT=1} + α2·y_t1 + α3·x1 + α4·1{x2=0} + e`, `e ~ N(0, σ²)`, szacowany na r = 578 obserwacjach kompletnych (jeden wspólny model dla obu grup).
Imputacja Bayesowska (nieinformatywny rozkład a priori), dla każdej z m = 500 imputacji:
1. losowanie `σ̃² = σ̂²·ν / χ²_ν`, ν = r − p,
2. losowanie `β̃ ~ N(β̂, σ̃²(X'X)⁻¹)`,
3. losowanie `ỹ_t2,i = x_i'β̃ + σ̃·z_i`, `z_i ~ N(0,1)`, dla każdego braku,
4. **MNAR:** `ỹ_t2,i ← ỹ_t2,i + δ` dla braków w wybranej grupie, przeliczenie `chg = y_t2 − y_t1`.

Po imputacji model ANCOVA szacujemy na każdym zbiorze, a wyniki łączymy regułami Rubina (z poprawką Barnarda–Rubina na stopnie swobody).
Siatka: δ ∈ {0; −0,1; …; −2,0}, to samo ziarno dla każdego δ, dzięki czemu różnice między scenariuszami wynikają wyłącznie z δ.
Test poprawności: dla δ = 0 wynik jest identyczny z częścią 3b (efekt 0,5384; SE 0,1973; p = 0,0066).

## 3. Wyniki: δ tylko w TRT=1

| δ | efekt TRT1−TRT2 | SE | 95% CI | p | decyzja |
|---|---|---|---|---|---|
| 0 (MAR) | 0,538 | 0,197 | [0,151; 0,926] | 0,0066 | istotny |
| −0,3 | 0,471 | 0,197 | [0,084; 0,859] | 0,0173 | istotny |
| −0,5 | 0,427 | 0,198 | [0,039; 0,815] | 0,0313 | istotny |
| −0,6 | 0,405 | 0,198 | [0,016; 0,793] | 0,0413 | istotny |
| −0,7 | 0,382 | 0,198 | [−0,007; 0,771] | 0,0540 | nieistotny |
| −0,8 | 0,360 | 0,198 | [−0,029; 0,749] | 0,0698 | nieistotny |
| −1,0 | 0,315 | 0,198 | [−0,075; 0,705] | 0,1128 | nieistotny |
| −1,5 | 0,204 | 0,200 | [−0,189; 0,596] | 0,3087 | nieistotny |
| −2,0 | 0,092 | 0,202 | [−0,304; 0,488] | 0,6485 | nieistotny |

Pełna tabela: `wyniki_3c/tipping_trt1.csv`. Wykres: `wyniki_3c/w_tipping_trt1.png`.

![tipping](wyniki_3c/w_tipping_trt1.png)

**Punkt krytyczny: δ\* ≈ −0,67** (na siatce zmiana decyzji między −0,6 a −0,7; doprecyzowanie metodą Brenta: −0,6708).
Przy δ\* efekt wynosi 0,389 (SE 0,198), a dolna granica 95% CI wynosi 0. Efekt zmniejsza się liniowo o ok. 0,223 na jednostkę δ.
Odpowiada to udziałowi braków w TRT=1 (85/380 = 0,224), więc wynik jest zgodny z oczekiwaniem teoretycznym.
Wrażliwość na losowanie: dla 8 ziaren δ\* mieści się w przedziale [−0,74; −0,66], średnia −0,69, sd 0,026.

## 4. Czy taki pesymizm jest realny?
| wielkość | wartość |
|---|---|
| |δ\*| / sd CHG w TRT=1 (sd = 1,88) | 0,36 |
| obserwowana średnia CHG, TRT=1 | 0,584 |
| średnia CHG brakujących TRT=1 przy MAR | 0,527 |
| średnia CHG brakujących TRT=1 po przesunięciu o δ\* | −0,144 |
| obserwowana średnia CHG, TRT=2 | 0,072 |

Żeby wynik przestał być istotny, brakujący pacjenci z grupy leczonej musieliby średnio **nie poprawić się, a nawet nieznacznie pogorszyć** (średnia zmiana −0,14),
podczas gdy obserwowani leczeni poprawiają się o 0,58. Różnica to ok. 0,36 odchylenia standardowego zmiany. Jest to więc przesunięcie umiarkowane, nie ekstremalne.
Jeśli brak wyników wynikał z tego, że leczenie nie działało lub miało skutki uboczne (typowy mechanizm rezygnacji), taki scenariusz nie jest nierealny.
Wniosek o efekcie leczenia jest zatem **odporny na łagodny, ale nie na umiarkowany pesymizm** wobec brakujących. Należy go raportować z zastrzeżeniem, że przy δ ≈ −0,7 CI obejmuje 0.
Wartość δ nie jest estymowalna z danych. O jej realności musi rozstrzygać wiedza merytoryczna.

## 5. Warianty dodatkowe
**A. δ tylko w TRT=2** (pesymizm wobec efektu: δ > 0, kontrola radzi sobie lepiej): punkt krytyczny **δ₂\* ≈ 0,45** (0,24 sd CHG w TRT=1).
Potrzebne przesunięcie jest mniejsze niż w TRT=1, bo w TRT=2 brakuje więcej danych (142/425 = 33%).
Nachylenie wynosi ok. 0,34 na jednostkę δ wobec 0,22 w TRT=1. Wniosek jest bardziej wrażliwy na założenia dotyczące grupy kontrolnej.

**B. to samo δ w obu grupach** (δ < 0): efekt rośnie, a nie maleje (od 0,538 do 0,763 przy δ = −2; `tipping_obie_grupy.csv`).
Gorsze wyniki brakujących w obu grupach obniżają bardziej średnią kontroli (więcej braków), więc różnica grup się powiększa. Symetryczny pesymizm nie jest więc zachowawczy.
Aby sprawdzić odporność, scenariusz musi być **asymetryczny**: gorsze wyniki w grupie leczonej i/lub lepsze w kontrolnej.

**C. mapa δ₁ × δ₂** (`w_mapa_delta1_delta2.png`): granica istotności jest w przybliżeniu prostą. Efekt ≈ 0,538 + 0,223·δ₁ − 0,336·δ₂, więc obie asymetryczne korekty kumulują się.
Np. połączenie δ₁ = −0,25 i δ₂ = 0,25 wystarcza, by zbliżyć się do granicy.

![mapa](wyniki_3c/w_mapa_delta1_delta2.png)

## 6. Ograniczenia
- δ jest stałe dla wszystkich brakujących w grupie, a rzeczywisty mechanizm może zależeć od y_t1 lub x1.
- Model imputacyjny jest wspólny dla obu grup (wariant osobny dla grup: część osoby 5), a rozrzut CHG różni się między grupami (sd 1,88 vs 2,80).
- Analiza wrażliwości nie dowodzi MAR ani MNAR, pokazuje tylko, jak daleko trzeba odejść od MAR, by zmienić wniosek.

## 7. Pliki
`wyniki_3c/`: `tipping_trt1.csv`, `tipping_trt2.csv`, `tipping_obie_grupy.csv`, `tipping_ziarna.csv`, `plausibility_delta.csv`, `mapa_p_delta1_delta2.csv`, `podsumowanie_3c.csv`, `wydruk_mnar_ka02.txt`, wykresy PNG.
