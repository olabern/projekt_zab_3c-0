# Implementacja algorytmów na potrzeby zadania

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats

# Definicje zmiennych
Y_VAR = "y_t2" # zmienna z brakami (imputowana)
BASE_VAR = "y_t1" # pomiar poczatkowy (kowariant w ANCOVAie)
TRT_VAR = "trt" # czynnik: 1 = poddani dzialaniu, 2 = kontrola
IMP_COVARS = ("trt", "y_t1", "x1", "x2") # predyktory modelu imputacyjnego
IMP_CLASS = ("trt", "x2") # cechy skokowe -> zmienne zero-jedynkowe


# Macierz na potrzeby reszty obliczeń
def design_matrix(df: pd.DataFrame, covars, class_vars, levels=None):
    cols, names = [np.ones(len(df))], ["Intercept"]
    levels = {} if levels is None else levels
    for v in covars:
        if v in class_vars:
            lev = levels.get(v, sorted(df[v].dropna().unique()))
            for L in lev[:-1]:
                cols.append((df[v].to_numpy() == L).astype(float))
                names.append(f"{v}={L}")
        else:
            cols.append(df[v].to_numpy(dtype=float))
            names.append(v)
    return np.column_stack(cols), names

def fit_imputation_model(X_obs: np.ndarray, y_obs: np.ndarray) -> dict:
    r, p = X_obs.shape
    XtX_inv = np.linalg.inv(X_obs.T @ X_obs)
    beta_hat = XtX_inv @ X_obs.T @ y_obs
    resid = y_obs - X_obs @ beta_hat
    dof = r - p
    sigma2_hat = float(resid @ resid) / dof
    # Czynnik Choleskiego macierzy (X'X)^-1: numpy zwraca dolna trojkatna C (CC' = (X'X)^-1).
    # Wtedy C u ~ N(0, (X'X)^-1), tak samo jak dla gornej trojkatnej A' (A'A = (X'X)^-1)
    chol = np.linalg.cholesky(XtX_inv)
    return dict(beta_hat=beta_hat, sigma2_hat=sigma2_hat, dof=dof,
                chol=chol, XtX_inv=XtX_inv, r=r, p=p)

def draw_parameters(fit: dict, rng: np.random.Generator):
    # Jedno losowanie (sigma2~, beta~) z rozkladu a posteriori
    sigma2_t = fit["sigma2_hat"] * fit["dof"] / rng.chisquare(fit["dof"])
    u = rng.standard_normal(fit["p"])
    beta_t = fit["beta_hat"] + np.sqrt(sigma2_t) * (fit["chol"] @ u)
    return sigma2_t, beta_t


def impute(df: pd.DataFrame, m: int = 500, seed: int = 2012,
           delta: float = 0.0, delta_group=1,
           y: str = Y_VAR, covars=IMP_COVARS, class_vars=IMP_CLASS,
           by=None, base: str = BASE_VAR, trt: str = TRT_VAR) -> list[pd.DataFrame]:
    """Imputacja wielokrotna zmiennej y (monotoniczny wzorzec: braki tylko w y).
    df          : dane wejsciowe (braki jako NaN w kolumnie y)
    m           : liczba imputacji
    seed        : ziarno generatora (odtwarzalnosc)
    delta       : przesuniecie wartosci IMPUTOWANYCH (scenariusz MNAR,
                  delta=0 -> MAR
    delta_group : poziom `trt`, w ktorym stosujemy przesuniecie (domyslnie 1),
                  "all" / None -> przesuniecie we wszystkich grupach
    by          : None -> jeden wspolny model imputacyjny (domyslnie);
                  nazwa zmiennej (np. "trt") -> osobny model w kazdej grupie
    Zwracane: lista m DataFrame'ow z kolumnami: _imputation_, imp (1 = wartosc
    imputowana) oraz przeliczona zmienna chg = y - base.
    """
    rng = np.random.default_rng(seed)
    df = df.reset_index(drop=True)
    miss = df[y].isna().to_numpy()
    groups = [np.ones(len(df), bool)] if by is None else \
             [(df[by] == g).to_numpy() for g in sorted(df[by].unique())]
    cov_used = [c for c in covars if c != by]
    levels = {v: sorted(df[v].dropna().unique()) for v in class_vars}

    # Dopasowanie modelu imputacyjnego w kazdej grupie (raz, na danych obserwowanych)
    fits = []
    for g in groups:
        X, _ = design_matrix(df.loc[g], cov_used, class_vars, levels)
        obs_g, mis_g = ~miss[g], miss[g]
        fits.append((g, fit_imputation_model(X[obs_g], df.loc[g, y].to_numpy()[obs_g]),
                     X[mis_g]))

    if delta_group in (None, "all"):
        shift_mask = miss.copy()
    else:
        shift_mask = miss & (df[trt] == delta_group).to_numpy()

    out = []
    for l in range(1, m + 1):
        yy = df[y].to_numpy(dtype=float).copy()
        for g, fit, X_mis in fits:
            if X_mis.shape[0] == 0:
                continue
            sigma2_t, beta_t = draw_parameters(fit, rng)
            y_imp = X_mis @ beta_t + np.sqrt(sigma2_t) * rng.standard_normal(X_mis.shape[0])
            idx = np.flatnonzero(g & miss)
            yy[idx] = y_imp
        yy[shift_mask] += delta # MNAR: przesuniecie delta
        d = df.copy()
        d[y] = yy
        d["chg"] = d[y] - d[base]
        d["imp"] = miss.astype(int)
        d["_imputation_"] = l
        out.append(d)
    return out

# Model analizy: ANCOVA chg ~ TRT + Y_T1
def ancova(d: pd.DataFrame, chg: str = "chg", base: str = BASE_VAR, trt: str = TRT_VAR,
           trt_levels=(1, 2)) -> dict:
    d = d.loc[d[chg].notna()]
    trt_ind = (d[trt] == trt_levels[0]).to_numpy(float)
    X = np.column_stack([np.ones(len(d)), trt_ind, d[base].to_numpy(float)])
    yv = d[chg].to_numpy(float)
    n, p = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ yv
    res = yv - X @ b
    s2 = float(res @ res) / (n - p)
    cov = s2 * XtX_inv
    # Predykcja dla sredniej wartosci kowariantu
    xbar = d[base].mean()
    L = {trt_levels[0]: np.array([1, 1, xbar]), trt_levels[1]: np.array([1, 0, xbar])}
    est = {"Intercept": b[0], f"{trt}={trt_levels[0]}": b[1], base: b[2]}
    var = {"Intercept": cov[0, 0], f"{trt}={trt_levels[0]}": cov[1, 1], base: cov[2, 2]}
    for lev, c in L.items():
        est[f"LSM {trt}={lev}"] = float(c @ b)
        var[f"LSM {trt}={lev}"] = float(c @ cov @ c)
    c = L[trt_levels[0]] - L[trt_levels[1]]
    est[f"LSM diff {trt_levels[0]}-{trt_levels[1]}"] = float(c @ b)
    var[f"LSM diff {trt_levels[0]}-{trt_levels[1]}"] = float(c @ cov @ c)
    return dict(est=est, var=var, n=n, df_resid=n - p, sigma2=s2, beta=b, cov=cov)

def complete_case(df: pd.DataFrame, y: str = Y_VAR, base: str = BASE_VAR, **kw) -> pd.DataFrame:
    # ANCOVA na obserwacjach kompletnych (MCAR) - ten sam format co analyze()
    d = df.assign(chg=df[y] - df[base])
    fit = ancova(d, base=base, **kw)
    rows = []
    for k in fit["est"]:
        se = np.sqrt(fit["var"][k]); t = fit["est"][k] / se
        q = stats.t.ppf(0.975, fit["df_resid"])
        rows.append(dict(parametr=k, estimate=fit["est"][k], se=se,
                         ci_low=fit["est"][k] - q * se, ci_high=fit["est"][k] + q * se,
                         df=fit["df_resid"], t=t, p=2 * stats.t.sf(abs(t), fit["df_resid"])))
    return pd.DataFrame(rows).set_index("parametr")



# Reguly Rubina
def rubin(estimates, variances, vcom: float | None = None, alpha: float = 0.05) -> dict:
    q = np.asarray(estimates, float); u = np.asarray(variances, float)
    m = len(q)
    theta = q.mean()
    s2w = u.mean()
    s2m = q.var(ddof=1) if m > 1 else 0.0
    total = s2w + (1 + 1 / m) * s2m
    se = np.sqrt(total)
    r = (1 + 1 / m) * s2m / s2w
    v_rubin = (m - 1) * (1 + 1 / r) ** 2 if s2m > 0 else np.inf
    gamma = (1 + 1 / m) * s2m / total
    if vcom is not None and s2m > 0:
        v_obs = (1 - gamma) * vcom * (vcom + 1) / (vcom + 3)
        v = 1 / (1 / v_rubin + 1 / v_obs)
    else:
        v = v_rubin
    lam = (r + 2 / (v + 3)) / (r + 1)
    eff = 1 / (1 + lam / m)
    tq = stats.t.ppf(1 - alpha / 2, v) if np.isfinite(v) else stats.norm.ppf(1 - alpha / 2)
    t = theta / se
    p = 2 * (stats.t.sf(abs(t), v) if np.isfinite(v) else stats.norm.sf(abs(t)))
    return dict(estimate=theta, se=se, ci_low=theta - tq * se, ci_high=theta + tq * se,
                df=v, t=t, p=p, within=s2w, between=s2m, total=total,
                r=r, gamma=gamma, lambda_=lam, efficiency=eff, df_rubin=v_rubin, m=m)


def analyze(imputed_list: list[pd.DataFrame], small_sample: bool = True, **ancova_kw) -> pd.DataFrame:
    """ANCOVA na kazdym uzupelnionym zbiorze + laczenie regulami Rubina
    small_sample=True -> stopnie swobody z vcom = n - p """
    fits = [ancova(d, **ancova_kw) for d in imputed_list]
    vcom = fits[0]["df_resid"] if small_sample else None
    rows = []
    for k in fits[0]["est"]:
        res = rubin([f["est"][k] for f in fits], [f["var"][k] for f in fits], vcom=vcom)
        rows.append(dict(parametr=k, **res))
    return pd.DataFrame(rows).set_index("parametr")


def regression_imputation_limit(df, y=Y_VAR, covars=IMP_COVARS, class_vars=IMP_CLASS,
                                base=BASE_VAR, **kw) -> dict:
    """Granica oszacowania punktowego MI przy m -> inf dla parametrow liniowych:
    ANCOVA na zbiorze uzupelnionym wartosciami oczekiwanymi x_i beta_hat.
    (E[beta~] = beta_hat, E[u] = 0, a estymator MNK jest liniowy w y.)
    Sluzy do walidacji silnika: srednia MI musi zbiegac do tej wartosci."""
    df = df.reset_index(drop=True)
    miss = df[y].isna().to_numpy()
    X, _ = design_matrix(df, covars, class_vars)
    fit = fit_imputation_model(X[~miss], df.loc[~miss, y].to_numpy(float))
    d = df.copy()
    d.loc[miss, y] = X[miss] @ fit["beta_hat"]
    d["chg"] = d[y] - d[base]
    return ancova(d, base=base, **kw)["est"]
