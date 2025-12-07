"""Simulador de Dados para B3"""
import numpy as np
from typing import List
import sys
sys.path.append('..')
from configuracao.parametros import AtivosBrasil

class SimuladorB3:
    """Simula dados realistas da B3."""
    
    def __init__(self, semente: int = 42):
        np.random.seed(semente)
        self.ativos = AtivosBrasil.obter_todos()
    
    def simular_preco_gbm(self, preco_inicial: float, volatilidade: float,
                          n_dias: int = 252, mu: float = 0.10) -> np.ndarray:
        """Simula preços via GBM."""
        dt = 1/252
        retornos = np.random.normal(mu * dt, volatilidade * np.sqrt(dt), n_dias)
        return preco_inicial * np.exp(np.cumsum(retornos))
    
    def simular_portfolio_completo(self, n_dias: int = 252) -> dict:
        """Simula portfólio com todos os ativos da B3."""
        dados = {}
        correlacao = AtivosBrasil.obter_matriz_correlacao()
        L = np.linalg.cholesky(correlacao)
        
        Z = np.random.randn(len(self.ativos), n_dias)
        Z_corr = L @ Z
        
        for i, ativo in enumerate(self.ativos):
            dt = 1/252
            retornos = 0.10 * dt + ativo.volatilidade * np.sqrt(dt) * Z_corr[i]
            precos = ativo.preco_inicial * np.exp(np.cumsum(retornos))
            dados[ativo.codigo] = {
                'nome': ativo.nome,
                'setor': ativo.setor,
                'precos': precos,
                'retornos': np.diff(np.log(precos)),
                'volatilidade': ativo.volatilidade,
                'beta': ativo.beta
            }
        
        return dados
    
    def gerar_ibovespa_sintetico(self, n_dias: int = 252) -> np.ndarray:
        """Gera índice Ibovespa sintético."""
        dt = 1/252
        retornos = np.random.normal(0.12 * dt, 0.22 * np.sqrt(dt), n_dias)
        return 120000 * np.exp(np.cumsum(retornos))
