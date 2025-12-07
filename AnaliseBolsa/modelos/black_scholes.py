"""
Modelo Black-Scholes
Autor: Luiz Tiago Wilcke
"""
import numpy as np
from scipy.stats import norm
from dataclasses import dataclass

@dataclass
class PrecificacaoOpcao:
    preco_call: float
    preco_put: float
    delta_call: float
    delta_put: float
    gamma: float
    theta_call: float
    theta_put: float
    vega: float
    rho_call: float
    rho_put: float

class BlackScholes:
    """Modelo Black-Scholes para precificação de opções."""
    
    def __init__(self, S: float, K: float, T: float, r: float, sigma: float):
        """
        Args:
            S: Preço spot do ativo
            K: Preço de exercício (strike)
            T: Tempo até vencimento (anos)
            r: Taxa livre de risco anual
            sigma: Volatilidade anual
        """
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        
        self.d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
        self.d2 = self.d1 - sigma*np.sqrt(T)
    
    def preco_call(self) -> float:
        """Preço da call europeia."""
        return self.S * norm.cdf(self.d1) - self.K * np.exp(-self.r*self.T) * norm.cdf(self.d2)
    
    def preco_put(self) -> float:
        """Preço da put europeia (paridade put-call)."""
        return self.K * np.exp(-self.r*self.T) * norm.cdf(-self.d2) - self.S * norm.cdf(-self.d1)
    
    def delta_call(self) -> float:
        return norm.cdf(self.d1)
    
    def delta_put(self) -> float:
        return norm.cdf(self.d1) - 1
    
    def gamma(self) -> float:
        return norm.pdf(self.d1) / (self.S * self.sigma * np.sqrt(self.T))
    
    def vega(self) -> float:
        return self.S * norm.pdf(self.d1) * np.sqrt(self.T) / 100
    
    def theta_call(self) -> float:
        t1 = -self.S * norm.pdf(self.d1) * self.sigma / (2*np.sqrt(self.T))
        t2 = -self.r * self.K * np.exp(-self.r*self.T) * norm.cdf(self.d2)
        return (t1 + t2) / 365
    
    def calcular_todas_gregas(self) -> PrecificacaoOpcao:
        return PrecificacaoOpcao(
            preco_call=self.preco_call(),
            preco_put=self.preco_put(),
            delta_call=self.delta_call(),
            delta_put=self.delta_put(),
            gamma=self.gamma(),
            theta_call=self.theta_call(),
            theta_put=self.theta_call() + self.r*self.K*np.exp(-self.r*self.T)/365,
            vega=self.vega(),
            rho_call=self.K * self.T * np.exp(-self.r*self.T) * norm.cdf(self.d2) / 100,
            rho_put=-self.K * self.T * np.exp(-self.r*self.T) * norm.cdf(-self.d2) / 100
        )
    
    @staticmethod
    def volatilidade_implicita(preco_mercado: float, S: float, K: float, 
                                T: float, r: float, tipo: str = 'call') -> float:
        """Calcula volatilidade implícita via Newton-Raphson."""
        sigma = 0.25
        for _ in range(100):
            bs = BlackScholes(S, K, T, r, sigma)
            preco_modelo = bs.preco_call() if tipo == 'call' else bs.preco_put()
            vega = bs.vega() * 100
            
            if abs(vega) < 1e-10:
                break
            
            sigma = sigma - (preco_modelo - preco_mercado) / vega
            sigma = max(0.01, min(sigma, 5.0))
            
            if abs(preco_modelo - preco_mercado) < 1e-6:
                break
        
        return sigma
