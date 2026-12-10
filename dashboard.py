
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

from src.backtesting import Backtesting


# ==================================================
# 1. CONFIGURATION DU DASHBOARD
# ==================================================

st.set_page_config(
    page_title="Climate Risk Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("Climate Risk — Portfolio Analytics")

st.caption(
    "Optimisation de portefeuille et stress test "
    "climatique sur le marché canadien"
)


# ==================================================
# 2. CHARGEMENT DES DONNEES
# ==================================================

@st.cache_data
def load_data():
    return pd.read_pickle("data/dashboard_data.pkl")


data = load_data()

returns_test = data["returns_test"]
risk_free_test = data["risk_free_test"]
df_portefeuilles = data["portefeuilles"]
climate_views = data["climate_views"]

df_performance = data["performance_historique"]

capital_initial = data["capital_initial"]
prix_initial = data["prix_carbone_initial"]


# ==================================================
# 3. PARAMETRES INTERACTIFS
# ==================================================

st.sidebar.header("Scénario climatique")

prix_carbone = st.sidebar.slider(
    "Prix du carbone (CAD/tCO₂e)",
    min_value=0,
    max_value=500,
    value=150,
    step=10
)

date_choc = st.sidebar.date_input(
    "Date du choc climatique",
    value=pd.Timestamp("2025-07-01").date(),
    min_value=returns_test.index.min().date(),
    max_value=returns_test.index.max().date()
)

date_choc = pd.Timestamp(date_choc)

# Première séance boursière disponible

date_choc = returns_test.index[
    returns_test.index >= date_choc
][0]

st.sidebar.info(
    f"Séance du choc : {date_choc:%d/%m/%Y}"
)

st.sidebar.markdown("---")

st.sidebar.subheader("Hypothèses constantes")

st.sidebar.write("Taux de couverture : 50 %")
st.sidebar.write("Pricing power : 30 %")
st.sidebar.write("Taux d'imposition : 26 %")
st.sidebar.write("Taux d'actualisation : 8 %")
st.sidebar.write("Horizon du choc : 5 ans")


# ==================================================
# 4. SIMULATION DU CHOC CLIMATIQUE
# ==================================================

# Le choc évolue proportionnellement au prix du carbone

choc_climatique = (
    climate_views * prix_carbone / prix_initial
)

# Exclusion de XIC du scénario stressé

returns_stress = returns_test.drop(
    columns="XIC.TO"
).copy()

portefeuilles_stress = df_portefeuilles.drop(
    columns="Benchmark_XIC",
    index="XIC.TO"
)

choc_climatique = choc_climatique.reindex(
    returns_stress.columns
)

if not np.isfinite(choc_climatique).all():
    st.error("Les chocs climatiques contiennent des valeurs invalides.")
    st.stop()

if (choc_climatique <= -1).any():
    st.error("Le choc entraîne une perte de valorisation supérieure ou égale à 100 %.")
    st.stop()

# Application du choc à la date sélectionnée

returns_stress.loc[date_choc] = (
    (1 + returns_stress.loc[date_choc])
    * (1 + choc_climatique)
    - 1
)


# ==================================================
# 5. BACKTESTING AVEC CHOC
# ==================================================

backtest_stress = Backtesting(
    returns_stress,
    risk_free_test,
    portefeuilles_stress,
    capital_initial=capital_initial
)

df_performance_stress = (
    backtest_stress.performance_metrics()
)

df_performance_stress = (
    df_performance_stress.sort_values(
        "Sharpe",
        ascending=False
    )
)


# ==================================================
# 6. COMPARAISON DES PERFORMANCES
# ==================================================

comparaison = pd.DataFrame({
    "Capital historique":
        df_performance["Capital final"],

    "Capital stress":
        df_performance_stress["Capital final"],

    "Rendement historique":
        df_performance["Rendement cumule"],

    "Rendement stress":
        df_performance_stress["Rendement cumule"],

    "Sharpe historique":
        df_performance["Sharpe"],

    "Sharpe stress":
        df_performance_stress["Sharpe"],

    "Volatilite historique":
        df_performance["Volatilite"],

    "Volatilite stress":
        df_performance_stress["Volatilite"]
})

comparaison = comparaison.drop(
    index="Benchmark_XIC"
)

comparaison["Perte capital CAD"] = (
    comparaison["Capital historique"]
    - comparaison["Capital stress"]
)

comparaison["Impact rendement (pts)"] = (
    comparaison["Rendement stress"]
    - comparaison["Rendement historique"]
) * 100

comparaison["Impact Sharpe"] = (
    comparaison["Sharpe stress"]
    - comparaison["Sharpe historique"]
)

comparaison = comparaison.sort_values(
    "Sharpe stress",
    ascending=False
)


# ==================================================
# 7. INDICATEURS PRINCIPAUX
# ==================================================

best_sharpe = comparaison["Sharpe stress"].idxmax()

best_resilience = (
    comparaison["Perte capital CAD"].idxmin()
)

best_return = (
    comparaison["Rendement stress"].idxmax()
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Prix du carbone",
    f"{prix_carbone} CAD"
)

col2.metric(
    "Meilleur Sharpe",
    f"{comparaison.loc[best_sharpe, 'Sharpe stress']:.3f}"
)
col2.caption(best_sharpe)

col3.metric(
    "Meilleur rendement",
    f"{comparaison.loc[best_return, 'Rendement stress']:.2%}"
)
col3.caption(best_return)

col4.metric(
    "Perte minimale",
    f"{comparaison.loc[best_resilience, 'Perte capital CAD']:.2f} CAD"
)
col4.caption(best_resilience)

# ==================================================
# COMPARAISON DES PONDERATIONS
# ==================================================

st.divider()
st.subheader("Comparaison des allocations initiales")

poids = df_portefeuilles.drop(
    index="XIC.TO",
    columns="Benchmark_XIC"
)

modeles = list(poids.columns)

col1, col2 = st.columns(2)

with col1:
    modele_1 = st.selectbox(
        "Premier portefeuille",
        options=modeles,
        index=modeles.index("Market_Cap")
    )

with col2:
    modele_2 = st.selectbox(
        "Deuxième portefeuille",
        options=modeles,
        index=modeles.index("Lasso_Climat")
    )

# Construction du graphique

fig_poids = px.bar(
    poids[[modele_1, modele_2]],
    barmode="group",
    labels={
        "index": "Entreprise",
        "value": "Pondération",
        "variable": "Portefeuille"
    },
    title=f"{modele_1} vs {modele_2}",
    text_auto=".1%"
)

fig_poids.update_yaxes(tickformat=".0%")

fig_poids.update_layout(
    height=500,
    xaxis_tickangle=-45,
    legend_title_text="Portefeuille"
)

fig_poids.update_traces(textposition="outside")

if modele_1 == modele_2:
    st.warning("Sélectionnez deux portefeuilles différents.")
else:
    st.plotly_chart(
        fig_poids,
        use_container_width=True
    )
# ==================================================
# 8. EVOLUTION DU CAPITAL
# ==================================================

capital_historique = (
    (1 + returns_test).cumprod()
    @ df_portefeuilles.reindex(returns_test.columns)
) * capital_initial

capital_stress = (
    (1 + returns_stress).cumprod()
    @ portefeuilles_stress.reindex(returns_stress.columns)
) * capital_initial


# ==================================================
# 9. SELECTION DES PORTEFEUILLES
# ==================================================

st.divider()

st.subheader("Évolution des portefeuilles")

selection = st.multiselect(
    "Portefeuilles à afficher",
    options=list(df_portefeuilles.columns),
    default=list(df_portefeuilles.columns)
)

selection_stress = [
    nom for nom in selection
    if nom in capital_stress.columns
]

# Même couleur pour chaque portefeuille

palette = px.colors.qualitative.Alphabet

couleurs = {
    nom: palette[i % len(palette)]
    for i, nom in enumerate(df_portefeuilles.columns)
}


# ==================================================
# 10. GRAPHIQUES INTERACTIFS
# ==================================================

fig_historique = px.line(
    capital_historique[selection],
    title="Backtest historique — Sans choc",
    color_discrete_map=couleurs,
    labels={
        "value": "Capital (CAD)",
        "index": "Date",
        "variable": "Portefeuille"
    }
)

fig_stress = px.line(
    capital_stress[selection_stress],
    title="Backtest stressé — Avec choc carbone",
    color_discrete_map=couleurs,
    labels={
        "value": "Capital (CAD)",
        "index": "Date",
        "variable": "Portefeuille"
    }
)

# Ligne verticale représentant le choc

fig_stress.add_vline(
    x=date_choc.to_pydatetime(),
    line_dash="dash",
    line_color="red"
)

# Même échelle verticale pour les deux graphiques

y_min = min(
    capital_historique.min().min(),
    capital_stress.min().min()
) * 0.98

y_max = max(
    capital_historique.max().max(),
    capital_stress.max().max()
) * 1.02

for fig in [fig_historique, fig_stress]:

    fig.update_yaxes(range=[y_min, y_max])

    fig.update_layout(
        height=550,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            y=-0.20
        )
    )

col1, col2 = st.columns(2)

with col1:
    st.plotly_chart(
        fig_historique,
        use_container_width=True
    )

with col2:
    st.plotly_chart(
        fig_stress,
        use_container_width=True
    )


# ==================================================
# 11. TABLEAU COMPARATIF
# ==================================================

st.divider()

st.subheader("Comparaison avec et sans choc climatique")

st.dataframe(
    comparaison.style.format({
        "Capital historique": "{:,.2f}",
        "Capital stress": "{:,.2f}",

        "Rendement historique": "{:.2%}",
        "Rendement stress": "{:.2%}",

        "Sharpe historique": "{:.3f}",
        "Sharpe stress": "{:.3f}",

        "Volatilite historique": "{:.2%}",
        "Volatilite stress": "{:.2%}",

        "Perte capital CAD": "{:.2f}",
        "Impact rendement (pts)": "{:+.2f}",
        "Impact Sharpe": "{:+.3f}"
    }).background_gradient(
        subset=["Perte capital CAD"],
        cmap="RdYlGn_r"
    ),
    use_container_width=True
)


# ==================================================
# 12. RESILIENCE CLIMATIQUE
# ==================================================

st.subheader("Pertes financières liées au choc carbone")

fig_pertes = px.bar(
    comparaison.reset_index().sort_values(
        "Perte capital CAD"
    ),
    x="Perte capital CAD",
    y="index",
    orientation="h",
    color="Perte capital CAD",
    color_continuous_scale="RdYlGn_r",
    labels={
        "index": "Portefeuille",
        "Perte capital CAD": "Perte financière (CAD)"
    }
)

fig_pertes.update_layout(
    height=500,
    yaxis=dict(autorange="reversed")
)

st.plotly_chart(
    fig_pertes,
    use_container_width=True
)


# ==================================================
# 13. EFFICACITE DE LA CONTRAINTE CARBONE
# ==================================================

st.subheader("Protection apportée par la contrainte carbone")

protection = {}

for modele in [
    "OLS",
    "Ridge",
    "Lasso",
    "Black-Litterman"
]:

    perte_standard = comparaison.loc[
        f"{modele}_Standard",
        "Perte capital CAD"
    ]

    perte_climat = comparaison.loc[
        f"{modele}_Climat",
        "Perte capital CAD"
    ]

    protection[modele] = {
        "Perte Standard (CAD)": perte_standard,

        "Perte Climat (CAD)": perte_climat,

        "Pertes evitees (CAD)":
            perte_standard - perte_climat,

        "Protection climatique (%)": (
            (1 - perte_climat / perte_standard) * 100
            if perte_standard > 1e-8
            else np.nan
        )
    }

df_protection = pd.DataFrame(protection).T

st.dataframe(
    df_protection.round(2),
    use_container_width=True
)


# ==================================================
# 14. EXPORTATION DES RESULTATS
# ==================================================

st.download_button(
    label="Télécharger les résultats CSV",
    data=comparaison.to_csv().encode("utf-8-sig"),
    file_name="comparaison_climatique.csv",
    mime="text/csv"
)

st.caption(
    "Les allocations initiales sont conservées. "
    "Le choc climatique est hypothétique et ponctuel. "
    "XIC.TO est exclu du scénario stressé."
)