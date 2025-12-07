"""Testes Estatísticos Inferenciais"""
import numpy as np
from scipy.stats import norm

class TesteNormalidade:
    """Testes de normalidade para retornos."""
    
    @staticmethod
    def jarque_bera(dados: np.ndarray) -> dict:
        n = len(dados)
        media = np.mean(dados)
        std = np.std(dados)
        
        m3 = np.mean((dados - media)**3)
        m4 = np.mean((dados - media)**4)
        
        S = m3 / (std**3)  # Assimetria
        K = m4 / (std**4)  # Curtose
        
        JB = n/6 * (S**2 + (K-3)**2/4)
        pvalor = 1 - norm.cdf(np.sqrt(JB))
        
        return {'estatistica': JB, 'pvalor': pvalor, 'normal': pvalor > 0.05,
                'assimetria': S, 'curtose': K}

class TesteHipotese:
    """Testes de hipótese."""
    
    @staticmethod
    def teste_t_uma_amostra(dados: np.ndarray, mu0: float = 0) -> dict:
        n = len(dados)
        media = np.mean(dados)
        std = np.std(dados, ddof=1)
        
        t = (media - mu0) / (std / np.sqrt(n))
        pvalor = 2 * (1 - norm.cdf(abs(t)))
        
        return {'estatistica_t': t, 'pvalor': pvalor, 'rejeitar_h0': pvalor < 0.05}
    
    @staticmethod
    def teste_retorno_zero(retornos: np.ndarray) -> dict:
        return TesteHipotese.teste_t_uma_amostra(retornos, 0)
