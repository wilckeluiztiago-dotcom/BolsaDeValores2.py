"""
Estatísticas Descritivas
Autor: Luiz Tiago Wilcke
"""
import numpy as np
from dataclasses import dataclass

@dataclass
class EstatisticasDescritivas:
    media: float
    mediana: float
    desvio_padrao: float
    variancia: float
    minimo: float
    maximo: float
    amplitude: float
    assimetria: float
    curtose: float
    percentil_25: float
    percentil_75: float

class CalculadorEstatisticas:
    """Calcula estatísticas descritivas completas."""
    
    @staticmethod
    def calcular(dados: np.ndarray) -> EstatisticasDescritivas:
        n = len(dados)
        media = np.mean(dados)
        std = np.std(dados)
        
        # Momentos padronizados
        m3 = np.mean((dados - media)**3)
        m4 = np.mean((dados - media)**4)
        assimetria = m3 / (std**3) if std > 0 else 0
        curtose = m4 / (std**4) - 3 if std > 0 else 0
        
        return EstatisticasDescritivas(
            media=float(np.mean(dados)),
            mediana=float(np.median(dados)),
            desvio_padrao=float(std),
            variancia=float(np.var(dados)),
            minimo=float(np.min(dados)),
            maximo=float(np.max(dados)),
            amplitude=float(np.max(dados) - np.min(dados)),
            assimetria=float(assimetria),
            curtose=float(curtose),
            percentil_25=float(np.percentile(dados, 25)),
            percentil_75=float(np.percentile(dados, 75))
        )

class CalculadorRetornos:
    """Calcula diferentes tipos de retornos."""
    
    @staticmethod
    def retorno_simples(precos: np.ndarray) -> np.ndarray:
        return np.diff(precos) / precos[:-1]
    
    @staticmethod
    def retorno_log(precos: np.ndarray) -> np.ndarray:
        return np.diff(np.log(precos))
    
    @staticmethod
    def retorno_acumulado(retornos: np.ndarray) -> np.ndarray:
        return np.cumprod(1 + retornos) - 1
    
    @staticmethod
    def retorno_anualizado(retornos: np.ndarray, dias_uteis: int = 252) -> float:
        retorno_total = np.prod(1 + retornos) - 1
        n_dias = len(retornos)
        return (1 + retorno_total) ** (dias_uteis / n_dias) - 1
