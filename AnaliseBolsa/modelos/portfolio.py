"""
Otimização de Portfólio
Autor: Luiz Tiago Wilcke
"""
import numpy as np
from scipy.optimize import minimize
from dataclasses import dataclass

@dataclass
class PortfolioOtimo:
    pesos: np.ndarray
    retorno_esperado: float
    volatilidade: float
    sharpe: float

class OtimizadorMarkowitz:
    """Otimização de portfólio por Markowitz (média-variância)."""
    
    def __init__(self, retornos: np.ndarray, taxa_livre_risco: float = 0.13):
        self.retornos = retornos
        self.rf = taxa_livre_risco / 252  # Diário
        self.n_ativos = retornos.shape[1]
        
        self.media = np.mean(retornos, axis=0)
        self.cov = np.cov(retornos.T)
    
    def _volatilidade_portfolio(self, pesos: np.ndarray) -> float:
        return np.sqrt(pesos @ self.cov @ pesos)
    
    def _retorno_portfolio(self, pesos: np.ndarray) -> float:
        return pesos @ self.media
    
    def _sharpe_negativo(self, pesos: np.ndarray) -> float:
        ret = self._retorno_portfolio(pesos)
        vol = self._volatilidade_portfolio(pesos)
        return -(ret - self.rf) / vol if vol > 0 else 0
    
    def portfolio_minima_variancia(self) -> PortfolioOtimo:
        """Encontra portfólio de mínima variância global."""
        restricoes = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}
        limites = [(0, 1) for _ in range(self.n_ativos)]
        
        resultado = minimize(
            self._volatilidade_portfolio,
            np.ones(self.n_ativos) / self.n_ativos,
            method='SLSQP', bounds=limites, constraints=restricoes
        )
        
        pesos = resultado.x
        return PortfolioOtimo(
            pesos=pesos,
            retorno_esperado=self._retorno_portfolio(pesos) * 252,
            volatilidade=self._volatilidade_portfolio(pesos) * np.sqrt(252),
            sharpe=-self._sharpe_negativo(pesos) * np.sqrt(252)
        )
    
    def portfolio_maximo_sharpe(self) -> PortfolioOtimo:
        """Encontra portfólio tangente (máximo Sharpe)."""
        restricoes = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}
        limites = [(0, 1) for _ in range(self.n_ativos)]
        
        resultado = minimize(
            self._sharpe_negativo,
            np.ones(self.n_ativos) / self.n_ativos,
            method='SLSQP', bounds=limites, constraints=restricoes
        )
        
        pesos = resultado.x
        return PortfolioOtimo(
            pesos=pesos,
            retorno_esperado=self._retorno_portfolio(pesos) * 252,
            volatilidade=self._volatilidade_portfolio(pesos) * np.sqrt(252),
            sharpe=-self._sharpe_negativo(pesos) * np.sqrt(252)
        )
    
    def fronteira_eficiente(self, n_pontos: int = 50) -> tuple:
        """Calcula fronteira eficiente."""
        ret_min = self.portfolio_minima_variancia().retorno_esperado
        ret_max = np.max(self.media) * 252
        
        retornos_alvo = np.linspace(ret_min, ret_max, n_pontos)
        volatilidades = []
        
        for ret_alvo in retornos_alvo:
            restricoes = [
                {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
                {'type': 'eq', 'fun': lambda x, r=ret_alvo: self._retorno_portfolio(x) * 252 - r}
            ]
            limites = [(0, 1) for _ in range(self.n_ativos)]
            
            resultado = minimize(
                self._volatilidade_portfolio,
                np.ones(self.n_ativos) / self.n_ativos,
                method='SLSQP', bounds=limites, constraints=restricoes
            )
            
            volatilidades.append(resultado.fun * np.sqrt(252) if resultado.success else np.nan)
        
        return np.array(volatilidades), retornos_alvo
