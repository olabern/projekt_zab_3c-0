# Zadanie 1 (A), ka02 | Część 3c: MNAR / tipping point
# Plik wygenerowany z notebooka czesc3c_mnar_tipping.ipynb (te same komórki).
import matplotlib
matplotlib.use("Agg")   # zapis wykresów bez okna


# # Zadanie 1 (wersja A), zbiór `ka02` – Część 3c: MNAR i analiza punktu krytycznego (tipping point)
# 
# **Cel:** sprawdzić, jak odporny jest wniosek o istotności efektu TRT na założenie MAR.
# Do wartości `y_t2` uzupełnionych metodą MI dodajemy przesunięcie δ (scenariusz MNAR, *delta-adjustment*)
# i szukamy takiego δ, przy którym decyzja weryfikacyjna (p < 0,05) się zmienia.
# 
# **Model analizy (ANCOVA):** `chg = β0 + β1·TRT + β2·Y_T1 + ε`. Testujemy różnicę LS-means TRT=1 − TRT=2 (równą β1).
# 
# **Silnik MI** (`mi_engine.py`, część 3b, osoba 3): losowanie σ² i β z rozkładu a posteriori, imputacja `y_t2`, ANCOVA na każdym zbiorze, reguły Rubina.
# 
# Uruchamiaj komórki po kolei (`Shift+Enter`).


# ## 1. Konfiguracja i lokalizacja robocza
# `WORK_DIR` jest zdefiniowany na początku kodu. Po zmianie ścieżki wyniki da się odtworzyć.
# W Colabie repozytorium jest pobierane z GitHuba (`REPO_URL`), a po wrzuceniu projektu na własne repo zmień ten adres.

# ============ KONFIGURACJA (jedyne miejsce do zmiany ścieżek) ============
import sys, subprocess
from pathlib import Path

# Po wrzuceniu projektu na GitHub wpisz tu adres swojego repo (projekt_zab_3c)
REPO_URL = "https://github.com/KacperHajduk/projekt_zab_3a.git"
IN_COLAB = "google.colab" in sys.modules

try:                                   # uruchomienie jako skrypt .py
    WORK_DIR = Path(__file__).resolve().parent
except NameError:                      # uruchomienie w notebooku
    if (Path.cwd() / "mi_engine.py").exists():
        WORK_DIR = Path.cwd()          # notebook otwarty w folderze projektu
    else:
        WORK_DIR = (Path("/content") if IN_COLAB else Path.cwd()) / "projekt_zab_3c"

if not (WORK_DIR / "mi_engine.py").exists():   # np. świeża sesja Colaba
    subprocess.run(["git", "clone", "-q", REPO_URL, str(WORK_DIR)], check=True)

DATA_FILE = WORK_DIR / "data" / "ka02.csv"
REF_FILE = WORK_DIR / "wyniki_3a" / "ancova_mar_rubin.csv"   # wynik MAR z części 3b
OUT_DIR = WORK_DIR / "wyniki_3c"
OUT_DIR.mkdir(exist_ok=True)
print("WORK_DIR:", WORK_DIR, "| Colab:", IN_COLAB)


# ## 2. Importy i parametry
# - `M = 500`, `SEED = 2012` jak w części 3b (porównywalność). **Ziarno jest takie samo dla każdego δ**, więc losowania są identyczne, a krzywa efektu względem δ jest gładka (common random numbers).
# - `DELTA_GRID`: 0, −0,1, …, −2,0. Ujemne δ w TRT=1 oznacza, że brakujący w grupie leczonej radzą sobie gorzej, niż przewiduje MAR (pesymizm wobec efektu).

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import optimize

sys.path.insert(0, str(WORK_DIR))
import mi_engine as mi

M = 500
SEED = 2012
ALPHA = 0.05
DELTA_GRID = np.round(np.arange(0, -2.01, -0.1), 2)
DIFF = "LSM diff 1-2"                     # parametr testowany: różnica LS-means TRT1 - TRT2
KOL = {1: "#08519c", 2: "#e6550d"}        # kolory grup (jak w części 1)

pd.set_option("display.width", 170, "display.max_columns", 25,
              "display.float_format", lambda v: f"{v:,.4f}")
sns.set_theme(style="whitegrid")

def zapisz(fig, nazwa):
    fig.tight_layout()
    fig.savefig(OUT_DIR / nazwa, dpi=200, bbox_inches="tight")
    plt.show()


# ## 3. Dane
# `chg = y_t2 − y_t1`. Braki są tylko w `y_t2` (wzorzec monotoniczny).

df = pd.read_csv(DATA_FILE)
df["chg"] = df["y_t2"] - df["y_t1"]
n, n_mis = len(df), int(df["y_t2"].isna().sum())
print(f"n = {n}, braki y_t2 = {n_mis} ({n_mis / n:.1%})")
opis = df.groupby("trt").agg(n=("trt", "size"), braki=("y_t2", lambda s: int(s.isna().sum())),
                             sr_chg=("chg", "mean"), sd_chg=("chg", "std"))
opis["% braków"] = opis["braki"] / opis["n"] * 100
print(opis)
SD_CHG1 = df.loc[df.trt == 1, "chg"].std()   # sd zmiany w TRT=1 (do interpretacji δ)
SR_CHG1 = df.loc[df.trt == 1, "chg"].mean()


# ## 4. Test poprawności: δ = 0 odtwarza wynik MAR z części 3b
# Ten sam silnik, ziarno i *m* muszą dać dokładnie te liczby, które zapisała osoba 3.

imps0 = mi.impute(df, m=M, seed=SEED, delta=0.0, delta_group=1)   # MAR
res0 = mi.analyze(imps0)
ref = pd.read_csv(REF_FILE, index_col="parametr")
kol = ["estimate", "se", "p"]
print(pd.concat({"moje (δ=0)": res0[kol], "część 3b": ref[kol]}, axis=1).loc[["trt=1", DIFF]])
zgodne = np.allclose(res0[kol].values, ref.loc[res0.index, kol].values, rtol=1e-8)
print("\nZgodność z częścią 3b:", "TAK" if zgodne else "NIE – sprawdź ziarno, m i wersję silnika")
assert zgodne


# ## 5. Funkcja pomocnicza: analiza dla zadanego δ
# `run_delta` wywołuje silnik osoby 3 (`impute(df, m, seed, delta, delta_group)` i `analyze`) i zwraca statystyki różnicy grup:
# oszacowanie, SE, 95% CI, stopnie swobody, p oraz miary diagnostyczne MI (γ – ułamek informacji utraconej, λ).

def run_delta(delta, delta_group=1, m=M, seed=SEED):
    imps = mi.impute(df, m=m, seed=seed, delta=delta, delta_group=delta_group)
    r = mi.analyze(imps)
    d = r.loc[DIFF]
    return dict(delta=delta, estimate=d.estimate, se=d.se, ci_low=d.ci_low, ci_high=d.ci_high,
                df=d.df, t=d.t, p=d.p, gamma=d.gamma, lambda_=d.lambda_,
                lsm_trt1=r.loc["LSM trt=1", "estimate"], lsm_trt2=r.loc["LSM trt=2", "estimate"])


# ## 6. Pętla po δ (przesunięcie tylko w TRT=1)
# Dla każdego δ powtarzamy całą procedurę: imputacja (z tym samym ziarnem), przesunięcie wartości **imputowanych** w TRT=1 o δ, ANCOVA, reguły Rubina.
# Decyzja: efekt istotny, jeśli p < 0,05.

tab_tp = pd.DataFrame([run_delta(d) for d in DELTA_GRID])
tab_tp["decyzja"] = np.where(tab_tp.p < ALPHA, "istotny", "nieistotny")
print(tab_tp[["delta", "estimate", "se", "ci_low", "ci_high", "p", "decyzja"]].to_string(index=False))
tab_tp.to_csv(OUT_DIR / "tipping_trt1.csv", index=False)


# ## 7. Punkt krytyczny (tipping point)
# Szukamy δ*, dla którego p = 0,05. Najpierw znajdujemy pierwsze oczko siatki, na którym wynik przestaje być istotny, a potem doprecyzowujemy rozwiązanie metodą Brenta (`brentq`) dla funkcji `p(δ) − 0,05`. Ziarno jest stałe, więc `p(δ)` jest funkcją ciągłą.
# 
# **Kontrola:** przesunięcie dotyczy 85 z 380 osób TRT=1, więc efekt powinien zmieniać się w przybliżeniu o ≈ 0,22·δ. Sprawdzamy to nachyleniem z regresji `estimate ~ δ`.

nieist = tab_tp[tab_tp.p >= ALPHA]
d_hi = tab_tp.loc[tab_tp.p < ALPHA, "delta"].min()       # najmniejsze (najbardziej ujemne) δ nadal istotne
d_lo = nieist["delta"].max() if len(nieist) else np.nan  # największe δ nieistotne (najbliżej zera)
print(f"Siatka: ostatnie istotne δ = {d_hi}, pierwsze nieistotne δ = {d_lo}")

f = lambda d: run_delta(d)["p"] - ALPHA
DELTA_KRYT = optimize.brentq(f, d_lo, tab_tp.loc[tab_tp.delta > d_lo, "delta"].min(), xtol=1e-5)
res_kryt = run_delta(DELTA_KRYT)
print(f"\nPUNKT KRYTYCZNY δ* = {DELTA_KRYT:.4f}")
print(f"przy δ*: efekt = {res_kryt['estimate']:.4f}, SE = {res_kryt['se']:.4f}, "
      f"95% CI [{res_kryt['ci_low']:.4f}; {res_kryt['ci_high']:.4f}], p = {res_kryt['p']:.4f}")

nach = np.polyfit(tab_tp.delta, tab_tp.estimate, 1)[0]
print(f"\nNachylenie d(efekt)/dδ = {nach:.4f}  (oczekiwane ≈ udział brakujących w TRT=1 = {85/380:.4f})")
print(f"Efekt przy MAR = {tab_tp.estimate.iloc[0]:.4f}  ->  δ* ≈ -(efekt − 1,96·SE)/nachylenie (grube sprawdzenie): "
      f"{-(tab_tp.estimate.iloc[0] - 1.96*tab_tp.se.iloc[0]) / nach:.3f}")


# ## 8. Wykresy: efekt i p-value względem δ

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
ax[0].fill_between(tab_tp.delta, tab_tp.ci_low, tab_tp.ci_high, color=KOL[1], alpha=0.2, label="95% CI")
ax[0].plot(tab_tp.delta, tab_tp.estimate, "o-", color=KOL[1], ms=4, label="efekt TRT1 − TRT2")
ax[0].axhline(0, color="grey", ls="--", lw=1)
ax[0].axvline(DELTA_KRYT, color="#cb181d", ls=":", lw=1.6, label=f"δ* = {DELTA_KRYT:.2f}")
ax[0].set_xlabel("δ (przesunięcie wartości imputowanych w TRT=1)")
ax[0].set_ylabel("różnica LS-means zmiany CHG")
ax[0].set_title("Oszacowanie efektu a δ")
ax[0].legend()

ax[1].plot(tab_tp.delta, tab_tp.p, "o-", color=KOL[1], ms=4)
ax[1].axhline(ALPHA, color="grey", ls="--", lw=1, label="α = 0,05")
ax[1].axvline(DELTA_KRYT, color="#cb181d", ls=":", lw=1.6, label=f"δ* = {DELTA_KRYT:.2f}")
ax[1].set_xlabel("δ (przesunięcie wartości imputowanych w TRT=1)")
ax[1].set_ylabel("p-value")
ax[1].set_title("p-value a δ")
ax[1].legend()
fig.suptitle("Tipping-point analysis (MNAR, δ tylko w TRT=1), m = 500", y=1.02)
zapisz(fig, "w_tipping_trt1.png")


# ## 9. Czy taki pesymizm jest realny?
# δ* ma sens tylko w porównaniu ze skalą zmiany. Zestawiamy je z:
# - sd obserwowanej zmiany CHG w TRT=1 (efekt wielkości δ w jednostkach sd),
# - obserwowaną średnią zmianą w TRT=1,
# - średnią zmianą **brakujących** TRT=1 przy MAR (z imputacji) i po przesunięciu o δ*.

imp_chg1 = np.mean([d.loc[(d.imp == 1) & (d.trt == 1), "chg"].mean() for d in imps0])   # MAR
chg_mnar = imp_chg1 + DELTA_KRYT
tab_pl = pd.Series({
    "δ*": DELTA_KRYT,
    "sd CHG, TRT=1 (obserwowane)": SD_CHG1,
    "|δ*| / sd CHG (TRT=1)": abs(DELTA_KRYT) / SD_CHG1,
    "obserwowana średnia CHG, TRT=1": SR_CHG1,
    "średnia CHG brakujących TRT=1, MAR": imp_chg1,
    "średnia CHG brakujących TRT=1, po δ*": chg_mnar,
    "średnia CHG, TRT=2 (obserwowane)": df.loc[df.trt == 2, "chg"].mean(),
}).to_frame("wartość")
print(tab_pl)
tab_pl.to_csv(OUT_DIR / "plausibility_delta.csv")


# ## 10. Błąd Monte Carlo punktu krytycznego
# δ* zależy od ziarna (losowanie imputacji). Powtarzamy wyznaczenie δ* dla kilku ziaren i oceniamy rozrzut. Jeśli jest mały w porównaniu z |δ*|, wniosek jest stabilny.

def tipping(seed, lo=-0.2, hi=-1.5):
    g = lambda d: run_delta(d, seed=seed)["p"] - ALPHA
    return optimize.brentq(g, lo, hi, xtol=1e-4)

ziarna = [2012, 1, 2, 3, 4, 5, 6, 7]
dk = pd.Series({s: tipping(s) for s in ziarna}, name="δ*")
print(dk.to_frame())
print(f"\nśrednia δ* = {dk.mean():.3f}, sd = {dk.std():.3f}, zakres [{dk.min():.3f}; {dk.max():.3f}]")
dk.to_csv(OUT_DIR / "tipping_ziarna.csv")


# ## 11. Warianty dodatkowe
# Poza głównym scenariuszem (δ w TRT=1) sprawdzamy jeszcze:
# - **A.** δ tylko w TRT=2 (pesymizm wobec efektu oznacza tu δ > 0: kontrola radzi sobie lepiej),
# - **B.** to samo δ w obu grupach,
# - **C.** mapę dwuwymiarową δ₁ × δ₂.
# 
# Do wariantów B i C potrzebne są **różne** przesunięcia w grupach, a silnik ma jedno `delta`. Imputujemy więc raz (δ=0) i dodajemy przesunięcia do wartości oznaczonych `imp == 1` w każdej grupie osobno. Wynik jest równoważny wywołaniu silnika z danym δ, ponieważ przesunięcie jest dodawane po losowaniu, a ziarno jest to samo. Poniższa komórka to sprawdza.

def przesun(imps, d1=0.0, d2=0.0):
    """Dodaje d1 do imputowanych wartości TRT=1 i d2 do imputowanych TRT=2, przelicza chg."""
    out = []
    for d in imps:
        d = d.copy()
        d.loc[(d.imp == 1) & (d.trt == 1), "y_t2"] += d1
        d.loc[(d.imp == 1) & (d.trt == 2), "y_t2"] += d2
        d["chg"] = d["y_t2"] - d["y_t1"]
        out.append(d)
    return out

def wynik(imps):
    r = mi.analyze(imps)
    return r.loc[DIFF]

# Walidacja: przesun() == silnik (trzy scenariusze)
for d1, d2, dg in [(-0.7, 0, 1), (0, 0.5, 2), (-0.4, -0.4, "all")]:
    delta = d1 if dg == 1 else (d2 if dg == 2 else d1)
    a = wynik(przesun(imps0, d1, d2))
    b = mi.analyze(mi.impute(df, m=M, seed=SEED, delta=delta, delta_group=dg)).loc[DIFF]
    print(f"d1={d1}, d2={d2}, grupa={dg}: efekt {a.estimate:.6f} vs {b.estimate:.6f} | p {a.p:.6f} vs {b.p:.6f}")
    assert np.isclose(a.estimate, b.estimate) and np.isclose(a.p, b.p)
print("Walidacja przesun() – OK")

# A. δ tylko w TRT=2 (δ > 0 = pesymizm wobec efektu)
grid_pos = np.round(np.arange(0, 2.01, 0.1), 2)
tab_A = pd.DataFrame([{"delta2": d, **wynik(przesun(imps0, 0, d))[["estimate", "se", "ci_low", "ci_high", "p"]].to_dict()}
                      for d in grid_pos])
tab_A["decyzja"] = np.where(tab_A.p < ALPHA, "istotny", "nieistotny")
kA = optimize.brentq(lambda d: wynik(przesun(imps0, 0, d)).p - ALPHA, 0, 2, xtol=1e-5)
print(tab_A.to_string(index=False))
print(f"\nPunkt krytyczny wariantu A (δ w TRT=2): δ2* = {kA:.4f}")
tab_A.to_csv(OUT_DIR / "tipping_trt2.csv", index=False)

# B. to samo δ w obu grupach
def lsm_i_diff(imps):
    r = mi.analyze(imps)
    return dict(lsm1=r.loc["LSM trt=1", "estimate"], lsm2=r.loc["LSM trt=2", "estimate"],
                diff=r.loc[DIFF, "estimate"], se=r.loc[DIFF, "se"], p=r.loc[DIFF, "p"])
tab_B = pd.DataFrame([{"delta": d, **lsm_i_diff(przesun(imps0, d, d))} for d in DELTA_GRID])
print("\nWariant B (to samo δ w obu grupach):")
print(tab_B.iloc[::4].to_string(index=False))
tab_B.to_csv(OUT_DIR / "tipping_obie_grupy.csv", index=False)

# C. mapa dwuwymiarowa δ1 (TRT=1, ujemne) x δ2 (TRT=2, dodatnie): pesymizm w obu grupach naraz
g1 = np.round(np.arange(0, -2.01, -0.25), 2)
g2 = np.round(np.arange(0, 2.01, 0.25), 2)
est = np.zeros((len(g1), len(g2))); pv = np.zeros_like(est)
for i, d1 in enumerate(g1):
    for j, d2 in enumerate(g2):
        r = wynik(przesun(imps0, d1, d2))
        est[i, j], pv[i, j] = r.estimate, r.p
mapa = pd.DataFrame(pv, index=[f"δ1={x}" for x in g1], columns=[f"δ2={x}" for x in g2])
mapa.to_csv(OUT_DIR / "mapa_p_delta1_delta2.csv")

# kontur p = 0,05 tylko dla efektu DODATNIEGO (utrata istotności); drugi kraniec (istotny efekt ujemny) pomijamy
pv_poz = np.where(est > 0, pv, 1.0)
vmax = np.abs(est).max()
fig, ax = plt.subplots(figsize=(7.5, 5.6))
im = ax.pcolormesh(g2, g1, est, cmap="RdBu", vmin=-vmax, vmax=vmax, shading="nearest")
cs = ax.contour(g2, g1, pv_poz, levels=[ALPHA], colors="black", linewidths=2)
ax.clabel(cs, fmt={ALPHA: "p = 0,05"})
fig.colorbar(im, label="efekt TRT1 − TRT2")
ax.text(0.03, 0.03, "lewy górny róg od linii: efekt istotnie dodatni", transform=ax.transAxes, fontsize=8,
        bbox=dict(fc="white", alpha=0.8))
ax.set_xlabel("δ2 (TRT=2, dodatnie = kontrola lepsza)")
ax.set_ylabel("δ1 (TRT=1, ujemne = leczeni gorsi)")
ax.set_title("Efekt przy MNAR w obu grupach; linia: utrata istotności")
zapisz(fig, "w_mapa_delta1_delta2.png")


# ## 12. Podsumowanie wyników tej części

podsum = pd.DataFrame({
    "scenariusz": ["MAR (δ=0)", "MNAR: punkt krytyczny, δ w TRT=1", "MNAR: punkt krytyczny, δ w TRT=2"],
    "δ": [0.0, DELTA_KRYT, kA],
}).set_index("scenariusz")
podsum["|δ| / sd CHG(TRT=1)"] = podsum["δ"].abs() / SD_CHG1
print(podsum)
podsum.to_csv(OUT_DIR / "podsumowanie_3c.csv")
print("\nZapisane pliki:", sorted(p.name for p in OUT_DIR.iterdir()))
