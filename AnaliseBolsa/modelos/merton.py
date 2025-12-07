"""Modelo Merton Jump-Diffusion"""
import numpy as np

class ModeloMerton:
    """Modelo de Merton com saltos para preços de opções."""
    
    def __init__(self, S0: float, K: float, T: float, r: float, sigma: float,
                 lambda_: float = 0.5, mu_j: float = -0.05, sigma_j: float = 0.1):
        self.S0, self.K, self.T, self.r, self.sigma = S0, K, T, r, sigma
        self.lambda_ = lambda_  # Intensidade de saltos
        self.mu_j = mu_j        # Média do salto
        self.sigma_j = sigma_j  # Vol do salto
    
    def preco_call_formula(self, n_termos: int = 50) -> float:
        """Fórmula fechada de Merton."""
        from scipy.stats import norm
        
        k = np.exp(self.mu_j + 0.5 * self.sigma_j**2) - 1
        lambda_prima = self.lambda_ * (1 + k)
        
        preco = 0.0
        for n in range(n_termos):
            sigma_n = np.sqrt(self.sigma**2 + n * self.sigma_j**2 / self.T)
            r_n = self.r - self.lambda_ * k + n * np.log(1 + k) / self.T
            
            d1 = (np.log(self.S0/self.K) + (r_n + 0.5*sigma_n**2)*self.T) / (sigma_n*np.sqrt(self.T))
            d2 = d1 - sigma_n * np.sqrt(self.T)
            
            bs_call = self.S0 * norm.cdf(d1) - self.K * np.exp(-r_n*self.T) * norm.cdf(d2)
            
            peso = np.exp(-lambda_prima * self.T) * (lambda_prima * self.T)**n / np.math.factorial(n)
            preco += peso * bs_call
        
        return preco
    
    def simular_com_saltos(self, n_simulacoes: int = 10000, n_passos: int = 252) -> np.ndarray:
        """Simula trajetórias com saltos."""
        dt = self.T / n_passos
        S = np.zeros((n_simulacoes, n_passos + 1))
        S[:, 0] = self.S0
        
        k = np.exp(self.mu_j + 0.5 * self.sigma_j**2) - 1
        
        for t in range(n_passos):
            dW = np.random.randn(n_simulacoes) * np.sqrt(dt)
            N = np.random.poisson(self.lambda_ * dt, n_simulacoes)
            J = np.sum([np.random.normal(self.mu_j, self.sigma_j, n_simulacoes) 
                        for _ in range(int(np.max(N)))], axis=0) if np.max(N) > 0 else 0
            
            S[:, t+1] = S[:, t] * np.exp(
                (self.r - self.lambda_ * k - 0.5*self.sigma**2) * dt + 
                self.sigma * dW + J * (N > 0)
            )
        
        return S
