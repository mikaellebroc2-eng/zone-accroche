#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ZONE D'ACCROCHE
===============
Reproduit la méthode observée sur les captures (Discord / TradingView) :

  - graphique HEBDOMADAIRE, échelle LOGARITHMIQUE
  - canal de régression linéaire (log) sur 250 semaines, source = clôture
  - écart-type haut / bas = 3  ->  la "zone d'accroche" est la bande basse (-3 sigma)
  - critère de tendance : le canal doit être orienté à la hausse (tendance haussière weekly)
  - contexte : SMA 30, RSI 14, MACD, drawdown

L'outil est un outil d'ANALYSE TECHNIQUE : il calcule des niveaux et un statut.
Il ne dit pas d'acheter ou de vendre.

Utilisation :
    python zone_accroche.py                      -> lit tickers.txt
    python zone_accroche.py SU.PA BTC-USD QLD    -> tickers donnés en ligne de commande
    python zone_accroche.py --longueur 250 --ecart 3

Sources de données (par ordre) :
    1. donnees/<TICKER>.csv  (export TradingView ou Yahoo, si le fichier existe)
    2. Yahoo Finance via le module yfinance (cours hebdo automatiques)
"""
import argparse
import datetime as dt
import os
import sys

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# RÉGLAGES (à modifier ici si besoin)
# ----------------------------------------------------------------------------
LONGUEUR = 250          # nombre de semaines du canal (réglage observé : 250)
ECART_TYPE = 3.0        # multiplicateur d'écart-type haut et bas (réglage observé : 3 / 3)
SEUIL_PROCHE = 0.05     # clôture à moins de 5 % au-dessus de la bande basse -> "proche"
SEUIL_SURVEILLER = 0.10 # entre 5 % et 10 % -> "à surveiller"
HORIZON_PROJECTION = 13 # semaines pour projeter la bande basse (elle monte avec la pente)
LONGUEUR_MIN = 100      # en dessous, le canal est jugé trop court

DOSSIER = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------
# CHARGEMENT DES DONNÉES
# ----------------------------------------------------------------------------
def _en_hebdo(df):
    """Si les données sont journalières, on les agrège en semaines."""
    if len(df) < 3:
        return df
    pas = pd.Series(df.index).diff().median()
    if pas is not pd.NaT and pas < pd.Timedelta(days=4):
        df = df.resample("W-SUN").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
        ).dropna()
    return df


def charger_csv(chemin):
    df = pd.read_csv(chemin, sep=None, engine="python")
    df.columns = [str(c).strip().lower() for c in df.columns]
    col_date = next((c for c in ("time", "date", "datetime", "timestamp") if c in df.columns), None)
    if col_date is None:
        raise ValueError("colonne de date introuvable (time / date)")
    if pd.api.types.is_numeric_dtype(df[col_date]):
        idx = pd.to_datetime(df[col_date], unit="s")
    else:
        idx = pd.to_datetime(df[col_date], errors="coerce", utc=True).dt.tz_localize(None)
    df.index = idx
    renom = {"open": "Open", "high": "High", "low": "Low", "close": "Close"}
    manquantes = [c for c in renom if c not in df.columns]
    if manquantes:
        raise ValueError("colonnes manquantes : " + ", ".join(manquantes))
    df = df.rename(columns=renom)[["Open", "High", "Low", "Close"]]
    df = df.apply(pd.to_numeric, errors="coerce").dropna().sort_index()
    return _en_hebdo(df)


def charger_yahoo(ticker):
    try:
        import yfinance as yf  # import tardif : inutile si on travaille en CSV
    except ImportError:
        raise ValueError("module yfinance absent : lancez  pip install yfinance  "
                         "(ou déposez un CSV dans le dossier donnees/)")

    df = yf.Ticker(ticker).history(period="max", interval="1wk", auto_adjust=False)
    if df is None or df.empty:
        raise ValueError("aucune donnée renvoyée par Yahoo (ticker correct ?)")
    df = df[["Open", "High", "Low", "Close"]].copy()
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx
    return df.dropna().sort_index()


def charger(ticker):
    chemin = os.path.join(DOSSIER, "donnees", ticker + ".csv")
    if os.path.exists(chemin):
        return charger_csv(chemin), "CSV"
    return charger_yahoo(ticker), "Yahoo"


# ----------------------------------------------------------------------------
# INDICATEURS
# ----------------------------------------------------------------------------
def rsi_wilder(close, n=14):
    delta = close.diff()
    haut = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    bas = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = haut / bas.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def macd_hist_log(close, rapide=12, lent=26, signal=9):
    y = np.log(close)
    macd = y.ewm(span=rapide, adjust=False).mean() - y.ewm(span=lent, adjust=False).mean()
    sig = macd.ewm(span=signal, adjust=False).mean()
    return macd - sig


def force_tendance(r):
    """Libellé inspiré de TradingView (seuils approximatifs)."""
    a = abs(r)
    if a >= 0.9:
        return "très forte"
    if a >= 0.75:
        return "forte"
    if a >= 0.5:
        return "modérée"
    return "faible"


# ----------------------------------------------------------------------------
# CŒUR DE LA MÉTHODE
# ----------------------------------------------------------------------------
def analyser(df, longueur=LONGUEUR, k=ECART_TYPE):
    df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    fen = df.tail(longueur)
    n = len(fen)
    if n < LONGUEUR_MIN:
        raise ValueError(f"historique trop court ({n} semaines, minimum {LONGUEUR_MIN})")

    x = np.arange(n)
    y = np.log(fen["Close"].values)
    pente, ord_orig = np.polyfit(x, y, 1)
    mediane = ord_orig + pente * x
    sigma = float(np.std(y - mediane))           # écart-type des résidus (log)
    r = float(np.corrcoef(x, y)[0, 1])           # R de Pearson

    bas = np.exp(mediane - k * sigma)
    haut = np.exp(mediane + k * sigma)
    med = np.exp(mediane)

    dernier = fen.iloc[-1]
    cloture = float(dernier["Close"])
    plus_bas = float(dernier["Low"])
    bande_bas = float(bas[-1])
    bande_bas_proj = float(np.exp(ord_orig + pente * (n - 1 + HORIZON_PROJECTION) - k * sigma))

    dist_cloture = cloture / bande_bas - 1       # >0 : au-dessus de la bande
    dist_bas = plus_bas / bande_bas - 1

    touches = fen["Low"].values <= bas
    exces = float(np.min(fen["Low"].values / bas - 1))
    sommet = fen["Close"].cummax()
    dd = fen["Close"] / sommet - 1

    close_all = df["Close"]
    sma30 = close_all.rolling(30).mean().iloc[-1]
    rsi = rsi_wilder(close_all).iloc[-1]
    mh = macd_hist_log(close_all).iloc[-1]

    haussier = pente > 0
    if not haussier:
        statut = "HORS CRITÈRE (canal non haussier)"
    elif plus_bas <= bande_bas:
        statut = "ACCROCHE : bande basse touchée"
    elif dist_cloture <= SEUIL_PROCHE:
        statut = "ACCROCHE : proche"
    elif dist_cloture <= SEUIL_SURVEILLER:
        statut = "À SURVEILLER"
    else:
        statut = "LOIN"

    remarques = []
    if n < longueur:
        remarques.append(f"canal sur {n} semaines seulement")
    if haussier and force_tendance(r) == "faible":
        remarques.append("tendance haussière peu nette (R faible)")
    if cloture < bande_bas:
        remarques.append("clôture sous la bande basse")

    res = {
        "Date dernière barre": df.index[-1].date(),
        "Clôture": cloture,
        "Plus bas semaine": plus_bas,
        "Bande basse (-3σ)": bande_bas,
        "Distance clôture / bande (%)": dist_cloture * 100,
        "Distance plus bas / bande (%)": dist_bas * 100,
        f"Bande basse dans {HORIZON_PROJECTION} sem.": bande_bas_proj,
        "Médiane du canal": float(med[-1]),
        "Bande haute (+3σ)": float(haut[-1]),
        "Pente du canal (%/an)": (np.exp(pente * 52) - 1) * 100,
        "R (Pearson)": r,
        "Force de la tendance": force_tendance(r),
        "Statut": statut,
        "RSI 14": float(rsi),
        "Clôture vs SMA30 (%)": (cloture / sma30 - 1) * 100 if pd.notna(sma30) else np.nan,
        "MACD hist. (log)": "positif" if mh > 0 else "négatif",
        "Semaines sous la bande (fenêtre)": int(touches.sum()),
        "Excès max sous la bande (%)": exces * 100,
        "Drawdown actuel (%)": float(dd.iloc[-1] * 100),
        "Drawdown max fenêtre (%)": float(dd.min() * 100),
        "Semaines utilisées": n,
        "Remarques": " ; ".join(remarques),
    }
    courbes = {"fen": fen, "bas": bas, "haut": haut, "med": med,
               "pente": pente, "ord": ord_orig, "sigma": sigma, "n": n, "k": k}
    return res, courbes, df


# ----------------------------------------------------------------------------
# GRAPHIQUE
# ----------------------------------------------------------------------------
def tracer(ticker, nom, df, c, res, chemin_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fen = c["fen"]
    n = c["n"]
    pas = pd.Timedelta(days=7)
    futur = 26
    dates_f = [fen.index[-1] + pas * (i + 1) for i in range(futur)]
    xf = np.arange(n, n + futur)
    med_f = np.exp(c["ord"] + c["pente"] * xf)
    bas_f = np.exp(c["ord"] + c["pente"] * xf - c["k"] * c["sigma"])
    haut_f = np.exp(c["ord"] + c["pente"] * xf + c["k"] * c["sigma"])

    vue = df.tail(max(n, 300))
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                                  gridspec_kw={"height_ratios": [3.2, 1]})
    fig.patch.set_facecolor("#0b0e14")
    for a in (ax, ax2):
        a.set_facecolor("#0b0e14")
        a.tick_params(colors="#c8ccd4")
        for s in a.spines.values():
            s.set_color("#2a2f3a")
        a.grid(color="#1b212c", lw=0.6)

    couleurs = np.where(vue["Close"] >= vue["Open"], "#26a69a", "#ef5350")
    ax.vlines(vue.index, vue["Low"], vue["High"], colors=couleurs, lw=0.9)
    ax.plot(vue.index, vue["Close"].rolling(30).mean().reindex(vue.index),
            color="#f5d90a", lw=1.4, label="SMA 30")

    d_all = list(fen.index) + dates_f
    ax.plot(fen.index, c["haut"], color="#8d93a0", lw=1)
    ax.plot(fen.index, c["med"], color="#8d93a0", lw=0.9, ls="--")
    ax.plot(fen.index, c["bas"], color="#8d93a0", lw=1)
    ax.plot(dates_f, haut_f, color="#8d93a0", lw=0.8, ls=":")
    ax.plot(dates_f, med_f, color="#8d93a0", lw=0.7, ls=":")
    ax.plot(dates_f, bas_f, color="#5dd39e", lw=1.2, ls=":", label="Bande basse (-3σ), projetée")

    touche = fen["Low"].values <= c["bas"]
    if touche.any():
        ax.scatter(fen.index[touche], fen["Low"].values[touche], s=22, color="#5dd39e", zorder=5,
                   label="Plus bas ≤ bande basse")

    ax.set_yscale("log")
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 1.5, 2, 3, 5, 7), numticks=20))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:,.0f}".replace(",", " ") if v >= 100 else f"{v:.2f}".rstrip("0").rstrip(".")))
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_title(f"{ticker} {('- ' + nom) if nom else ''}   |   {res['Statut']}   |   "
                 f"clôture {res['Clôture']:.2f}  bande basse {res['Bande basse (-3σ)']:.2f}  "
                 f"({res['Distance clôture / bande (%)']:+.1f} %)",
                 color="#e6e9ef", fontsize=11, loc="left")
    leg = ax.legend(loc="upper left", facecolor="#0b0e14", edgecolor="#2a2f3a", labelcolor="#c8ccd4")

    rsi = rsi_wilder(df["Close"]).reindex(vue.index)
    ax2.plot(vue.index, rsi, color="#e6e9ef", lw=1)
    ax2.axhline(70, color="#8d93a0", lw=0.7, ls="--")
    ax2.axhline(30, color="#8d93a0", lw=0.7, ls="--")
    ax2.set_ylim(10, 100)
    ax2.set_ylabel("RSI 14", color="#c8ccd4")

    fig.tight_layout()
    fig.savefig(chemin_png, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)


# ----------------------------------------------------------------------------
# EXCEL
# ----------------------------------------------------------------------------
def ecrire_excel(lignes, chemin):
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    df = pd.DataFrame(lignes)
    ordre = {"ACCROCHE : bande basse touchée": 0, "ACCROCHE : proche": 1, "À SURVEILLER": 2,
             "LOIN": 3, "HORS CRITÈRE (canal non haussier)": 4}
    if "Statut" in df.columns:
        df["_o"] = df["Statut"].map(ordre).fillna(9)
        df["_d"] = df["Distance clôture / bande (%)"].fillna(9e9)
        df = df.sort_values(["_o", "_d"]).drop(columns=["_o", "_d"])

    with pd.ExcelWriter(chemin, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="Synthèse", index=False)
        ws = w.sheets["Synthèse"]
        ws.freeze_panes = "C2"
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F2A44")
            cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        ws.row_dimensions[1].height = 45
        couleurs = {"ACCROCHE : bande basse touchée": "B7E1CD", "ACCROCHE : proche": "D9EAD3",
                    "À SURVEILLER": "FFF2CC", "LOIN": "FFFFFF",
                    "HORS CRITÈRE (canal non haussier)": "EDEDED"}
        entetes = [c.value for c in ws[1]]
        i_statut = entetes.index("Statut") + 1 if "Statut" in entetes else None
        for row in ws.iter_rows(min_row=2):
            if i_statut:
                coul = couleurs.get(row[i_statut - 1].value)
                if coul:
                    for cell in row:
                        cell.fill = PatternFill("solid", fgColor=coul)
            for cell in row:
                if isinstance(cell.value, float):
                    cell.number_format = "0.00"
        for i, nom in enumerate(entetes, start=1):
            largeur = 12
            if nom in ("Statut", "Remarques"):
                largeur = 36
            elif nom == "Nom":
                largeur = 26
            ws.column_dimensions[get_column_letter(i)].width = largeur

        # feuille de méthode
        m = pd.DataFrame({"Paramètre": [
            "Échelle", "Pas de temps", "Canal", "Longueur", "Écart-type haut / bas", "Source",
            "Critère de tendance", "Zone d'accroche", "Statuts", "Limites"], "Valeur": [
            "Logarithmique", "Hebdomadaire (semaine en cours incluse)",
            "Régression linéaire du log du cours", "250 semaines (réglable)", "3 / 3", "Clôture",
            "Pente du canal > 0 (tendance haussière weekly)",
            "Bande basse (-3σ) : le plus bas de la semaine doit la toucher, ou la clôture en être proche",
            "touchée / proche (≤5 %) / à surveiller (≤10 %) / loin / hors critère",
            "Le canal est recalculé à chaque nouvelle barre : la bande bouge. "
            "Écarts possibles de quelques % avec TradingView. Outil d'analyse, pas un conseil."]})
        m.to_excel(w, sheet_name="Méthode", index=False)
        w.sheets["Méthode"].column_dimensions["A"].width = 26
        w.sheets["Méthode"].column_dimensions["B"].width = 110


# ----------------------------------------------------------------------------
# PROGRAMME PRINCIPAL
# ----------------------------------------------------------------------------
def lire_tickers(chemin):
    out = []
    with open(chemin, encoding="utf-8") as f:
        for ligne in f:
            ligne = ligne.split("#")[0].strip()
            if not ligne:
                continue
            parts = [p.strip() for p in ligne.split(";")]
            out.append((parts[0], parts[1] if len(parts) > 1 else ""))
    return out


def main():
    ap = argparse.ArgumentParser(description="Zone d'accroche : canal de régression log weekly ±3σ")
    ap.add_argument("tickers", nargs="*", help="tickers Yahoo (ex : SU.PA BTC-USD QLD)")
    ap.add_argument("--fichier", default=os.path.join(DOSSIER, "tickers.txt"))
    ap.add_argument("--longueur", type=int, default=LONGUEUR)
    ap.add_argument("--ecart", type=float, default=ECART_TYPE)
    ap.add_argument("--sans-graphiques", action="store_true")
    a = ap.parse_args()

    if a.tickers:
        liste = [(t, "") for t in a.tickers]
    elif os.path.exists(a.fichier):
        liste = lire_tickers(a.fichier)
    else:
        print("Aucun ticker : renseignez tickers.txt ou passez-les en argument.")
        return 1

    jour = dt.date.today().isoformat()
    sortie = os.path.join(DOSSIER, "resultats")
    dossier_png = os.path.join(sortie, "graphiques_" + jour)
    os.makedirs(dossier_png, exist_ok=True)

    lignes, erreurs = [], []
    for ticker, nom in liste:
        try:
            df, source = charger(ticker)
            res, courbes, df = analyser(df, a.longueur, a.ecart)
            ligne = {"Ticker": ticker, "Nom": nom, "Source": source}
            ligne.update(res)
            lignes.append(ligne)
            if not a.sans_graphiques:
                tracer(ticker, nom, df, courbes, res,
                       os.path.join(dossier_png, ticker.replace("/", "_") + ".png"))
            print(f"[OK ] {ticker:<10} {res['Statut']:<36} clôture {res['Clôture']:>10.2f}  "
                  f"bande basse {res['Bande basse (-3σ)']:>10.2f}  ({res['Distance clôture / bande (%)']:+6.1f} %)")
        except Exception as e:  # on continue avec les autres tickers
            erreurs.append((ticker, str(e)))
            print(f"[ERR] {ticker:<10} {e}")

    if lignes:
        chemin = os.path.join(sortie, f"zone_accroche_{jour}.xlsx")
        ecrire_excel(lignes, chemin)
        print(f"\nExcel   : {chemin}")
        if not a.sans_graphiques:
            print(f"Graphes : {dossier_png}")
    if erreurs:
        print("\nTickers en erreur :", ", ".join(t for t, _ in erreurs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
