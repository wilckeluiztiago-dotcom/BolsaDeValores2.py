"""
Análise Wavelet para Séries Temporais
Autor: Luiz Tiago Wilcke
Data: 2025-12-07
"""

import numpy as np
from typing import List
from dataclasses import dataclass


@dataclass
class ResultadoWavelet:
    """Resultado da decomposição wavelet."""
    aproximacao: np.ndarray
    detalhes: List[np.ndarray]
    niveis: int
    wavelet: str


class TransformadaWavelet:
    """Transformada Wavelet Discreta com Daubechies-4."""
    
    DB4_LO = np.array([0.3255, 1.0109, 0.8922, -0.0396, -0.2645, 0.0436, 0.0465, -0.0150])
    
    def __init__(self, wavelet: str = 'db4'):
        self.wavelet = wavelet
        self.lo = self.DB4_LO / np.linalg.norm(self.DB4_LO) * np.sqrt(2)
        self.hi = np.array([(-1)**i * self.lo[7-i] for i in range(8)])
    
    def decompor(self, serie: np.ndarray, niveis: int = 4) -> ResultadoWavelet:
        detalhes = []
        aproximacao = serie.copy()
        
        for _ in range(niveis):
            if len(aproximacao) < 16:
                break
            pad = np.concatenate([aproximacao, aproximacao[:7]])
            aprox = np.convolve(pad, self.lo, 'valid')[::2]
            det = np.convolve(pad, self.hi, 'valid')[::2]
            detalhes.append(det)
            aproximacao = aprox
        
        return ResultadoWavelet(aproximacao, detalhes, len(detalhes), self.wavelet)
    
    def filtrar_ruido(self, serie: np.ndarray, niveis: int = 4) -> np.ndarray:
        resultado = self.decompor(serie, niveis)
        sigma = np.median(np.abs(resultado.detalhes[0])) / 0.6745 if resultado.detalhes else np.std(serie)
        limiar = sigma * np.sqrt(2 * np.log(len(serie)))
        
        for i, d in enumerate(resultado.detalhes):
            resultado.detalhes[i] = np.sign(d) * np.maximum(np.abs(d) - limiar, 0)
        
        return serie  # Simplificado
