"""Carregador de Dados da B3"""
import numpy as np
from dataclasses import dataclass
from typing import List

@dataclass
class DadosAtivo:
    codigo: str
    nome: str
    datas: np.ndarray
    abertura: np.ndarray
    maxima: np.ndarray
    minima: np.ndarray
    fechamento: np.ndarray
    volume: np.ndarray

class CarregadorDados:
    """Carrega e gerencia dados de ativos da B3."""
    
    ATIVOS_B3 = {
        'PETR4': ('Petrobras PN', 35.0, 0.35),
        'VALE3': ('Vale ON', 68.0, 0.30),
        'ITUB4': ('Itaú PN', 32.0, 0.25),
        'BBDC4': ('Bradesco PN', 14.0, 0.28),
        'ABEV3': ('Ambev ON', 12.0, 0.22),
        'WEGE3': ('Weg ON', 45.0, 0.28),
        'MGLU3': ('Magazine Luiza ON', 2.5, 0.55),
        'RENT3': ('Localiza ON', 48.0, 0.32),
        'B3SA3': ('B3 ON', 12.0, 0.30),
        'SUZB3': ('Suzano ON', 55.0, 0.28),
    }
    
    @classmethod
    def listar_ativos(cls) -> List[str]:
        return list(cls.ATIVOS_B3.keys())
    
    @classmethod
    def obter_info(cls, codigo: str) -> tuple:
        return cls.ATIVOS_B3.get(codigo, ('Desconhecido', 100.0, 0.30))
    
    @classmethod
    def simular_dados(cls, codigo: str, n_dias: int = 252, semente: int = 42) -> DadosAtivo:
        """Simula dados históricos para um ativo da B3."""
        np.random.seed(semente)
        
        nome, preco_inicial, vol = cls.obter_info(codigo)
        
        # GBM para preços
        dt = 1/252
        retornos = np.random.normal(0.10 * dt, vol * np.sqrt(dt), n_dias)
        fechamento = preco_inicial * np.exp(np.cumsum(retornos))
        
        # OHLC sintético
        range_diario = np.random.uniform(0.01, 0.03, n_dias) * fechamento
        abertura = fechamento + np.random.uniform(-1, 1, n_dias) * range_diario * 0.3
        maxima = np.maximum(abertura, fechamento) + np.abs(np.random.normal(0, 1, n_dias)) * range_diario * 0.5
        minima = np.minimum(abertura, fechamento) - np.abs(np.random.normal(0, 1, n_dias)) * range_diario * 0.5
        
        volume = np.random.lognormal(15, 0.5, n_dias).astype(int)
        datas = np.arange(n_dias)
        
        return DadosAtivo(codigo, nome, datas, abertura, maxima, minima, fechamento, volume)
