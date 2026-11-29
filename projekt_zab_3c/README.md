# Projekt ZAB – zadanie 1 (wersja A), zbiór ka02 – część 3c (MNAR / tipping point)

Zakres (osoba 4): scenariusz **MNAR** metodą *delta-adjustment* i **analiza punktu krytycznego** (tipping point)
dla modelu ANCOVA `chg = b0 + b1*TRT + b2*Y_T1 + e`, wraz z interpretacją i wariantami dodatkowymi.

## Zawartość
- `czesc3c_mnar_tipping.ipynb` – notebook (Google Colab / Jupyter / VS Code), komórki z opisami
- `3c_mnar_ka02.py` – ten sam kod jako skrypt (wygenerowany z notebooka)
- `mi_engine.py` – silnik MI osoby 3 (część 3b), **bez zmian** (`impute`, `analyze`, `rubin`, `ancova`)
- `3c_raport.md` – tekst raportu dla części 3c (wyniki, interpretacja)
- `data/ka02.csv` – dane
- `wyniki_3a/ancova_mar_rubin.csv` – wynik MAR z części 3b (kopia, służy do testu poprawności δ=0)
- `wyniki_3c/` – tabele CSV, wykresy PNG, wydruk `wydruk_mnar_ka02.txt`
- `requirements.txt`

## Uruchomienie
**Google Colab:** wgraj `czesc3c_mnar_tipping.ipynb`, uruchom komórki po kolei. Pierwsza komórka sama pobierze
repozytorium (zmień `REPO_URL` na adres tego repo).

**Lokalnie (VS Code):**
```bash
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt ipykernel
python 3c_mnar_ka02.py            # albo otwórz notebook i wybierz kernel .venv
```
Ścieżki są zdefiniowane na początku kodu (`WORK_DIR`). Parametry: `M = 500`, `SEED = 2012`, siatka δ od 0 do −2 co 0,1.

## Wspólny interfejs (zgodny z częścią 3b)
- `mi.impute(df, m, seed, delta=0, delta_group=1)` zwraca listę uzupełnionych zbiorów
- `mi.analyze(lista)` zwraca wyniki połączone regułami Rubina
- parametr testowany: `LSM diff 1-2` (różnica LS-means TRT1 − TRT2, równa współczynnikowi przy TRT)

## Dla osoby 5 (podsumowanie, diagnostyka)
Gotowe do użycia w tabeli zbiorczej CC / MAR / MNAR i w raporcie:
- `wyniki_3c/tipping_trt1.csv` – efekt, SE, CI, p, γ, λ dla każdego δ (w tym δ = 0 = MAR)
- `wyniki_3c/podsumowanie_3c.csv`, `plausibility_delta.csv`, `tipping_ziarna.csv`
- wykresy: `w_tipping_trt1.png`, `w_mapa_delta1_delta2.png`
- w notebooku funkcja `run_delta(delta, delta_group, m, seed)` zwraca pojedynczy wiersz wyników dla zadanego scenariusza.
