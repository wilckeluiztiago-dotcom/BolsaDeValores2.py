"""Análise de Correlações"""
import numpy as np

class AnalisadorCorrelacao:
    """Calcula diferentes tipos de correlação."""
    
    @staticmethod
    def pearson(x: np.ndarray, y: np.ndarray) -> float:
        return float(np.corrcoef(x, y)[0, 1])
    
    @staticmethod
    def matriz_correlacao(dados: np.ndarray) -> np.ndarray:
        return np.corrcoef(dados.T)
    
    @staticmethod
    def spearman(x: np.ndarray, y: np.ndarray) -> float:
        rx = np.argsort(np.argsort(x))
        ry = np.argsort(np.argsort(y))
        return float(np.corrcoef(rx, ry)[0, 1])
    
    @staticmethod
    def correlacao_rolling(x: np.ndarray, y: np.ndarray, janela: int = 21) -> np.ndarray:
        n = len(x)
        corr = np.zeros(n)
        for i in range(janela-1, n):
            corr[i] = np.corrcoef(x[i-janela+1:i+1], y[i-janela+1:i+1])[0, 1]
        corr[:janela-1] = corr[janela-1]
        return corr
    
    @staticmethod
    def autocorrelacao(serie: np.ndarray, max_lag: int = 20) -> np.ndarray:
        n = len(serie)
        acf = np.zeros(max_lag + 1)
        acf[0] = 1.0
        for lag in range(1, max_lag + 1):
            acf[lag] = np.corrcoef(serie[lag:], serie[:-lag])[0, 1]
        return acf
