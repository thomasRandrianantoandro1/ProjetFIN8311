import pandas as pd
import numpy as np
import plotly.express as px


class Backtesting:

    def __init__(self, returns_test, risk_free_test,
                 portefeuilles, capital_initial=10000):

        self.returns_test = returns_test

        self.risk_free_test = risk_free_test.reindex(
            returns_test.index
        )

        self.portefeuilles = portefeuilles.reindex(
            returns_test.columns
        )

        self.capital_initial = capital_initial

    def evolution_capital(self):
        evolution_actifs = (1 + self.returns_test).cumprod()

        evolution_portefeuilles = (
                                          evolution_actifs @ self.portefeuilles
                                  ) * self.capital_initial

        return evolution_portefeuilles

    def rendements_portefeuilles(self):
        capital = self.evolution_capital()

        rendements = capital.pct_change()

        rendements.iloc[0] = (
                capital.iloc[0] / self.capital_initial - 1
        )

        return rendements

    def stress_test(self, choc_climatique, date_choc):
        returns_stress = self.returns_test.copy()

        date_choc = pd.Timestamp(date_choc)

        # Première séance boursière disponible
        date_choc = returns_stress.index[
            returns_stress.index >= date_choc
            ][0]

        # Sélection des entreprises concernées
        tickers = choc_climatique.index

        # Application du choc de valorisation
        returns_stress.loc[date_choc, tickers] = (
                (1 + returns_stress.loc[date_choc, tickers])
                * (1 + choc_climatique) - 1
        )

        return returns_stress

    def performance_metrics(self):
        rendements = self.rendements_portefeuilles()
        capital = self.evolution_capital()

        excess_returns = rendements.sub(
            self.risk_free_test, axis=0
        )

        rendement_cumule = (
                capital.iloc[-1] / self.capital_initial - 1
        )

        rendement_ann = (
                (1 + rendement_cumule)
                ** (252 / len(rendements)) - 1
        )

        volatilite = rendements.std() * np.sqrt(252)

        sharpe = (
                         excess_returns.mean() * 252
                 ) / volatilite

        downside_risk = np.sqrt(
            excess_returns.clip(upper=0).pow(2).mean()
        ) * np.sqrt(252)

        sortino = (
                          excess_returns.mean() * 252
                  ) / downside_risk

        drawdown = (
                capital / capital.cummax().clip(
            lower=self.capital_initial
        ) - 1
        )

        max_drawdown = drawdown.min()

        var_95 = -rendements.quantile(0.05)

        es_95 = -rendements.where(
            rendements.le(-var_95, axis=1)
        ).mean()

        return pd.DataFrame({
            "Capital final": capital.iloc[-1],
            "Rendement cumule": rendement_cumule,
            "Rendement annualise": rendement_ann,
            "Volatilite": volatilite,
            "Sharpe": sharpe,
            "Sortino": sortino,
            "Max Drawdown": max_drawdown,
            "VaR 95%": var_95,
            "ES 95%": es_95
        })

    def plot_performance(self):
        capital = self.evolution_capital()

        fig = px.line(
            capital,
            title="Backtesting des portefeuilles - 2025",
            template="plotly_white"
        )

        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Capital (CAD)",
            legend_title="Portefeuille"
        )

        fig.show()
