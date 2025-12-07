"""
Métricas de Risco
Autor: Luiz Tiago Wilcke
"""
import numpy as np
from dataclasses import dataclass

@dataclass
class MetricasRisco:
    var_95: float
    var_99: float
    cvar_95: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float

class CalculadorRisco:
    """Calcula métricas de risco para portfólios."""
    
    def __init__(self, taxa_livre_risco: float = 0.13):
        self.rf = taxa_livre_risco
    
    def var_parametrico(self, retornos: np.ndarray, confianca: float = 0.95) -> float:
        """Value at Risk paramétrico."""
        from scipy.stats import norm
        z = norm.ppf(1 - confianca)
        return -(np.mean(retornos) + z * np.std(retornos))
    
    def var_historico(self, retornos: np.ndarray, confianca: float = 0.95) -> float:
        """Value at Risk histórico."""
        return -np.percentile(retornos, (1 - confianca) * 100)
    
    def cvar(self, retornos: np.ndarray, confianca: float = 0.95) -> float:
        """Conditional VaR (Expected Shortfall)."""
        var = self.var_historico(retornos, confianca)
        return -np.mean(retornos[retornos < -var])
    
    def sharpe(self, retornos: np.ndarray) -> float:
        """Índice de Sharpe anualizado."""
        ret_anual = np.mean(retornos) * 252
        vol_anual = np.std(retornos) * np.sqrt(252)
        return (ret_anual - self.rf) / vol_anual if vol_anual > 0 else 0
    
    def sortino(self, retornos: np.ndarray) -> float:
        """Índice de Sortino (só downside risk)."""
        ret_anual = np.mean(retornos) * 252
        downside = retornos[retornos < 0]
        vol_down = np.std(downside) * np.sqrt(252) if len(downside) > 0 else 1
        return (ret_anual - self.rf) / vol_down
    
    def max_drawdown(self, precos: np.ndarray) -> float:
        """Máximo drawdown."""
        pico = np.maximum.accumulate(precos)
        drawdown = (pico - precos) / pico
        return float(np.max(drawdown))
    
    def calcular_todas(self, retornos: np.ndarray, precos: np.ndarray = None) -> MetricasRisco:
        if precos is None:
            precos = np.cumprod(1 + retornos) * 100
        
        mdd = self.max_drawdown(precos)
        ret_anual = np.mean(retornos) * 252
        
        return MetricasRisco(
            var_95=self.var_historico(retornos, 0.95),
            var_99=self.var_historico(retornos, 0.99),
            cvar_95=self.cvar(retornos, 0.95),
            sharpe=self.sharpe(retornos),
            sortino=self.sortino(retornos),
            max_drawdown=mdd,
            calmar=ret_anual / mdd if mdd > 0 else 0
        )
