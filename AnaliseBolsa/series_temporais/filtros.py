"""Filtros para Séries Temporais"""
import numpy as np

class FiltroKalman:
    """Filtro de Kalman para estimação de estados."""
    
    def __init__(self, A=1.0, H=1.0, Q=0.01, R=0.1):
        self.A, self.H, self.Q, self.R = A, H, Q, R
    
    def filtrar(self, observacoes: np.ndarray) -> np.ndarray:
        n = len(observacoes)
        x_est = np.zeros(n)
        P = 1.0
        x_est[0] = observacoes[0]
        
        for t in range(1, n):
            x_pred = self.A * x_est[t-1]
            P_pred = self.A * P * self.A + self.Q
            K = P_pred * self.H / (self.H * P_pred * self.H + self.R)
            x_est[t] = x_pred + K * (observacoes[t] - self.H * x_pred)
            P = (1 - K * self.H) * P_pred
        
        return x_est

class FiltroHP:
    """Filtro Hodrick-Prescott para extração de tendência."""
    
    @staticmethod
    def filtrar(serie: np.ndarray, lambda_: float = 1600) -> tuple:
        n = len(serie)
        D = np.zeros((n-2, n))
        for i in range(n-2):
            D[i, i:i+3] = [1, -2, 1]
        
        I = np.eye(n)
        tendencia = np.linalg.solve(I + lambda_ * D.T @ D, serie)
        ciclo = serie - tendencia
        return tendencia, ciclo
