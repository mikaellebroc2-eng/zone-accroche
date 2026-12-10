# -*- coding: utf-8 -*-
"""Zone d'accroche - version téléphone (Streamlit). Aucun Claude requis."""
import os
import tempfile

import streamlit as st

import graphique as gq
import zone_accroche as za

st.set_page_config(page_title="Zone d'accroche", page_icon="📈", layout="centered")

st.title("Zone d'accroche")
st.caption("Canal de régression log, hebdo, 250 semaines, ±3σ. Point d'entrée = bande basse.")


@st.cache_data(ttl=3600, show_spinner=False)
def rechercher(nom):
    return gq.chercher(nom)


@st.cache_data(ttl=3600, show_spinner=False)
def donnees(ticker):
    df, source = za.charger(ticker)
    return df


saisie = st.text_input("Nom de l'action", placeholder="Schneider, Vallourec, bitcoin, QLD…").strip()

if saisie:
    try:
        trouves = rechercher(saisie)
    except Exception:
        trouves = []
    options = [(s, n) for s, n, _ in trouves] or [(saisie.upper(), "")]
    # si la saisie est exactement un ticker, on le met en premier
    options.sort(key=lambda o: o[0].upper() != saisie.upper())
    etiquettes = [f"{s}  -  {n}" if n else s for s, n in options]
    choix = st.selectbox("Résultat", etiquettes) if len(options) > 1 else etiquettes[0]
    ticker, nom = options[etiquettes.index(choix)]

    try:
        with st.spinner("Calcul en cours..."):
            df = donnees(ticker)
            res, c, df = za.analyser(df)
    except Exception as e:
        st.error(f"Impossible de traiter {ticker} : {e}")
        st.stop()

    statut = res["Statut"]
    if statut.startswith("ACCROCHE"):
        st.success(statut)
    elif statut == "À SURVEILLER":
        st.warning(statut)
    elif statut.startswith("HORS"):
        st.error(statut)
    else:
        st.info(statut)

    a, b = st.columns(2)
    a.metric("Clôture", f"{res['Clôture']:,.2f}".replace(",", " "))
    b.metric("Point d'entrée (bande -3σ)", f"{res['Bande basse (-3σ)']:,.2f}".replace(",", " "),
             f"{res['Distance clôture / bande (%)']:+.1f} % de la clôture", delta_color="off")

    with tempfile.TemporaryDirectory() as tmp:
        png = os.path.join(tmp, "g.png")
        gq.tracer(ticker, nom, df, c, res, png, compact=True)
        st.image(png, width="stretch")

    with st.expander("Détails"):
        h = za.HORIZON_PROJECTION
        st.write(f"Bande basse dans {h} semaines : {res[f'Bande basse dans {h} sem.']:.2f}")
        st.write(f"Pente du canal : {res['Pente du canal (%/an)']:+.1f} %/an  |  R = {res['R (Pearson)']:.2f} "
                 f"({res['Force de la tendance']})")
        st.write(f"RSI 14 : {res['RSI 14']:.0f}  |  clôture vs moyenne 30 sem. : {res['Clôture vs SMA30 (%)']:+.1f} %")
        st.write(f"Semaines sous la bande (sur 250) : {res['Semaines sous la bande (fenêtre)']}  |  "
                 f"baisse max : {res['Drawdown max fenêtre (%)']:.0f} %")
        st.write(f"Dernière barre : {res['Date dernière barre']} (semaine en cours incluse)")

st.caption("Outil d'analyse technique : il donne des niveaux, pas un conseil d'achat. "
           "Le niveau peut différer de quelques % de TradingView.")
