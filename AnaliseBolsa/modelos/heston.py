"""Modelo de Heston (Volatilidade Estocástica)"""
import numpy as np

class ModeloHeston:
    """Modelo de Heston para opções com volatilidade estocástica."""
    
    def __init__(self, S0: float, K: float, T: float, r: float,
                 v0: float, kappa: float, theta: float, sigma_v: float, rho: float):
        self.S0, self.K, self.T, self.r = S0, K, T, r
        self.v0, self.kappa, self.theta = v0, kappa, theta
        self.sigma_v, self.rho = sigma_v, rho
    
    def simular_monte_carlo(self, n_simulacoes: int = 10000, n_passos: int = 252) -> tuple:
        """Simula preços usando Monte Carlo."""
        dt = self.T / n_passos
        S = np.zeros((n_simulacoes, n_passos + 1))
        v = np.zeros((n_simulacoes, n_passos + 1))
        S[:, 0] = self.S0
        v[:, 0] = self.v0
        
        for t in range(n_passos):
            Z1 = np.random.randn(n_simulacoes)
            Z2 = self.rho * Z1 + np.sqrt(1 - self.rho**2) * np.random.randn(n_simulacoes)
            
            v_pos = np.maximum(v[:, t], 0)
            v[:, t+1] = np.maximum(
                v_pos + self.kappa * (self.theta - v_pos) * dt + 
                self.sigma_v * np.sqrt(v_pos * dt) * Z2, 0
            )
            
            S[:, t+1] = S[:, t] * np.exp(
                (self.r - 0.5 * v_pos) * dt + np.sqrt(v_pos * dt) * Z1
            )
        
        return S, v
    
    def preco_call_mc(self, n_simulacoes: int = 10000) -> dict:
        """Preço de call via Monte Carlo."""
        S, _ = self.simular_monte_carlo(n_simulacoes)
        payoffs = np.maximum(S[:, -1] - self.K, 0)
        preco = np.exp(-self.r * self.T) * np.mean(payoffs)
        std_erro = np.std(payoffs) / np.sqrt(n_simulacoes)
        
        return {'preco': preco, 'erro_padrao': std_erro, 
                'ic_95': (preco - 1.96*std_erro, preco + 1.96*std_erro)}
