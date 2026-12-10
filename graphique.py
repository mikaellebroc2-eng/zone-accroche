#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GRAPHIQUE ZONE D'ACCROCHE - version simple
Vous tapez le nom d'une action, l'outil trace le graphique hebdo (échelle log)
avec le canal de régression 250 semaines +/-3 écarts-types et le POINT D'ENTRÉE
(bande basse), comme sur les modèles. Le graphique s'ouvre tout seul.
"""
import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

import zone_accroche as za

DOSSIER = os.path.dirname(os.path.abspath(__file__))
SORTIE = os.path.join(DOSSIER, "graphiques")
TYPES_OK = {"EQUITY", "ETF", "CRYPTOCURRENCY", "INDEX", "MUTUALFUND"}


# ----------------------------------------------------------------------------
# RECHERCHE DU TICKER A PARTIR DU NOM
# ----------------------------------------------------------------------------
def chercher(nom):
    url = ("https://query2.finance.yahoo.com/v1/finance/search?"
           + urllib.parse.urlencode({"q": nom, "quotesCount": 8, "newsCount": 0, "lang": "fr-FR"}))
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as r:
        data = json.loads(r.read().decode("utf-8"))
    out = []
    for q in data.get("quotes", []):
        if q.get("quoteType") in TYPES_OK and q.get("symbol"):
            out.append((q["symbol"], q.get("longname") or q.get("shortname") or "",
                        q.get("exchDisp") or ""))
    return out


def choisir_ticker(saisie):
    """Renvoie (ticker, nom). Si un CSV existe pour la saisie, on l'utilise tel quel."""
    if os.path.exists(os.path.join(DOSSIER, "donnees", saisie + ".csv")):
        return saisie, ""
    try:
        res = chercher(saisie)
    except Exception as e:
        print(f"  (recherche par nom impossible : {e})\n  -> j'essaie '{saisie}' comme ticker.")
        return saisie, ""
    if not res:
        print("  Aucun résultat par nom, j'essaie comme ticker.")
        return saisie, ""
    for s, n, _ in res:
        if s.upper() == saisie.upper():
            return s, n
    if len(res) == 1:
        return res[0][0], res[0][1]
    print("  Plusieurs résultats :")
    for i, (s, n, b) in enumerate(res, 1):
        print(f"   {i}. {s:<10} {n}  [{b}]")
    rep = input("  Numéro (Entrée = 1) : ").strip()
    i = int(rep) - 1 if rep.isdigit() and 1 <= int(rep) <= len(res) else 0
    return res[i][0], res[i][1]


# ----------------------------------------------------------------------------
# GRAPHIQUE
# ----------------------------------------------------------------------------
def tracer(ticker, nom, df, c, res, chemin_png, compact=False):
    """compact=True : format portrait pour téléphone (titre court, sans ligne d'infos)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

    fen, n = c["fen"], c["n"]
    futur = 26
    dates_f = [fen.index[-1] + pd.Timedelta(days=7) * (i + 1) for i in range(futur)]
    xf = np.arange(n, n + futur)
    bas_f = np.exp(c["ord"] + c["pente"] * xf - c["k"] * c["sigma"])
    med_f = np.exp(c["ord"] + c["pente"] * xf)
    haut_f = np.exp(c["ord"] + c["pente"] * xf + c["k"] * c["sigma"])

    vue = df.tail(max(n + 60, 400))
    fig, (ax, axr, axm) = plt.subplots(
        3, 1, figsize=(9, 12) if compact else (16, 9.5), sharex=True,
        gridspec_kw={"height_ratios": [4, 1.2, 1.2] if not compact else [4.5, 1.1, 1.1]})
    fig.patch.set_facecolor("#0b0e14")
    for a in (ax, axr, axm):
        a.set_facecolor("#0b0e14")
        a.tick_params(colors="#c8ccd4")
        for s in a.spines.values():
            s.set_color("#2a2f3a")
        a.grid(color="#1b212c", lw=0.6)

    # bougies
    haus = (vue["Close"] >= vue["Open"]).values
    col = np.where(haus, "#26a69a", "#ef5350")
    ax.vlines(vue.index, vue["Low"], vue["High"], colors=col, lw=0.8)
    ax.vlines(vue.index, vue["Open"], vue["Close"], colors=col, lw=2.6)
    ax.plot(vue.index, df["Close"].rolling(30).mean().reindex(vue.index),
            color="#f5d90a", lw=1.5, label="Moyenne 30 semaines")

    # canal
    gris = "#8d93a0"
    ax.plot(fen.index, c["haut"], color=gris, lw=1)
    ax.plot(fen.index, c["med"], color=gris, lw=0.9, ls="--")
    ax.plot(fen.index, c["bas"], color=gris, lw=1)
    ax.plot(dates_f, haut_f, color=gris, lw=0.8, ls=":")
    ax.plot(dates_f, med_f, color=gris, lw=0.7, ls=":")
    ax.plot(dates_f, bas_f, color="#5dd39e", lw=1.3, ls=":", label="Bande basse -3σ (projetée)")

    # point d'entrée
    niveau = res["Bande basse (-3σ)"]
    dernier = fen.index[-1]
    ax.axhline(niveau, color="#5dd39e", lw=0.8, ls=":", alpha=0.7)
    ax.annotate("", xy=(dernier, niveau), xytext=(dernier, niveau * 0.80),
                arrowprops=dict(arrowstyle="-|>", color="#5dd39e", lw=3, mutation_scale=22),
                zorder=6)
    ax.text(dernier, niveau * 0.78, f"POINT D'ENTRÉE\n{niveau:,.2f}".replace(",", " "),
            color="#5dd39e", ha="center", va="top", fontsize=11, fontweight="bold")
    touche = fen["Low"].values <= c["bas"]
    if touche.any():
        ax.scatter(fen.index[touche], fen["Low"].values[touche], s=18, color="#5dd39e",
                   zorder=5, label="Plus bas sous la bande")

    ax.set_yscale("log")
    bas_y = min(vue["Low"].min(), niveau * 0.7)
    ax.set_ylim(bas_y * 0.9, max(vue["High"].max(), haut_f.max()) * 1.1)
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 1.5, 2, 3, 5, 7), numticks=25))
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _: f"{v:,.0f}".replace(",", " ") if v >= 100 else f"{v:.2f}".rstrip("0").rstrip(".")))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.tick_right()

    tendance = "tendance haussière" if res["Pente du canal (%/an)"] > 0 else "TENDANCE NON HAUSSIÈRE : critère non rempli"
    if compact:
        ax.set_title(f"{ticker}  -  hebdo, échelle log", color="#e6e9ef", fontsize=13, loc="left")
    else:
        ax.set_title(f"{(nom + '  (' + ticker + ')') if nom else ticker}  -  hebdo, échelle log  |  {res['Statut']}",
                     color="#e6e9ef", fontsize=13, loc="left")
    if not compact:
      ax.text(0.005, 0.965,
            f"Clôture {res['Clôture']:,.2f}   |   point d'entrée {niveau:,.2f}   "
            f"({res['Distance clôture / bande (%)']:+.1f} %)   |   {tendance} "
            f"({res['Pente du canal (%/an)']:+.1f} %/an, R {res['R (Pearson)']:.2f})".replace(",", " "),
            transform=ax.transAxes, color="#c8ccd4", fontsize=10, va="top")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), facecolor="#0b0e14",
              edgecolor="#2a2f3a", labelcolor="#c8ccd4")

    # RSI
    rsi = za.rsi_wilder(df["Close"]).reindex(vue.index)
    axr.plot(vue.index, rsi, color="#e6e9ef", lw=1)
    axr.axhline(70, color=gris, lw=0.7, ls="--")
    axr.axhline(30, color=gris, lw=0.7, ls="--")
    axr.set_ylim(10, 100)
    axr.set_ylabel("RSI 14", color="#c8ccd4")
    axr.yaxis.tick_right()

    # MACD (log)
    y = np.log(df["Close"])
    macd = y.ewm(span=12, adjust=False).mean() - y.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    h = (macd - sig).reindex(vue.index)
    axm.bar(vue.index, h, width=5, color=np.where(h >= 0, "#26a69a", "#ef5350"))
    axm.plot(vue.index, macd.reindex(vue.index), color="#4aa3ff", lw=1)
    axm.plot(vue.index, sig.reindex(vue.index), color="#ff9f43", lw=1)
    axm.set_ylabel("MACD", color="#c8ccd4")
    axm.yaxis.tick_right()

    fig.text(0.01, 0.005, "Canal de régression log, 250 semaines, ±3 écarts-types. "
             "Outil d'analyse technique, pas un conseil d'achat.", color="#6b7280", fontsize=8)
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    fig.savefig(chemin_png, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)


def ouvrir(chemin):
    try:
        if hasattr(os, "startfile"):
            os.startfile(chemin)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", chemin])
        elif os.environ.get("DISPLAY"):
            subprocess.Popen(["xdg-open", chemin])
    except Exception:
        pass


# ----------------------------------------------------------------------------
def traiter(saisie):
    ticker, nom = choisir_ticker(saisie)
    print(f"  Téléchargement des cours de {ticker} ...")
    df, source = za.charger(ticker)
    res, c, df = za.analyser(df)
    os.makedirs(SORTIE, exist_ok=True)
    chemin = os.path.join(SORTIE, f"{ticker.replace('/', '_')}_{res['Date dernière barre']}.png")
    tracer(ticker, nom, df, c, res, chemin)
    print(f"\n  {res['Statut']}")
    print(f"  Clôture {res['Clôture']:.2f}  |  POINT D'ENTRÉE (bande basse -3σ) : {res['Bande basse (-3σ)']:.2f}"
          f"  ({res['Distance clôture / bande (%)']:+.1f} % de la clôture)")
    print(f"  Bande basse dans {za.HORIZON_PROJECTION} semaines : {res[f'Bande basse dans {za.HORIZON_PROJECTION} sem.']:.2f}")
    print(f"  Graphique : {chemin}\n")
    ouvrir(chemin)


def main():
    if len(sys.argv) > 1:
        traiter(" ".join(sys.argv[1:]))
        return
    print("=== ZONE D'ACCROCHE : tracer un graphique avec le point d'entrée ===")
    print("Tapez le nom d'une action (ex : Schneider, Vallourec, bitcoin, QLD). Entrée seule = quitter.\n")
    while True:
        saisie = input("Nom de l'action : ").strip()
        if not saisie:
            break
        try:
            traiter(saisie)
        except Exception as e:
            print(f"  Erreur : {e}\n")


if __name__ == "__main__":
    main()
