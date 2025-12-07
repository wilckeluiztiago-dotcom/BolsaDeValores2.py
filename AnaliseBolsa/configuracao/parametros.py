"""
Parâmetros Globais do Sistema de Análise de Bolsa
Autor: Luiz Tiago Wilcke
Data: 2025-12-07

Configurações para todos os módulos do sistema.
"""

from dataclasses import dataclass, field
from typing import List, Dict
import numpy as np


@dataclass
class ParametrosGerais:
    """Parâmetros gerais do sistema."""
    semente_aleatoria: int = 42
    precisao_decimal: int = 10
    num_simulacoes: int = 1000
    num_dias: int = 252  # Dias úteis por ano
    dt: float = 1/252  # Passo temporal (1 dia útil)


@dataclass
class ParametrosTeoriaNumeros:
    """Parâmetros para módulo de teoria dos números."""
    limite_primos: int = 10000
    niveis_fibonacci: int = 21
    precisao_zeta: int = 100


@dataclass
class ParametrosEquacoesDiferenciais:
    """Parâmetros para equações diferenciais."""
    # Movimento Browniano Geométrico
    mu_drift: float = 0.10  # 10% retorno anual esperado
    sigma_volatilidade: float = 0.25  # 25% volatilidade anual
    
    # Ornstein-Uhlenbeck
    theta_reversao: float = 0.15
    mu_media_longo_prazo: float = 0.0
    sigma_ou: float = 0.20
    
    # CIR (Cox-Ingersoll-Ross)
    kappa_velocidade: float = 0.5
    theta_nivel: float = 0.05
    sigma_cir: float = 0.1
    
    # Heston
    v0_variancia_inicial: float = 0.04
    kappa_heston: float = 2.0
    theta_heston: float = 0.04
    sigma_vol_vol: float = 0.3
    rho_correlacao: float = -0.7
    
    # Jump-Diffusion (Merton)
    lambda_intensidade: float = 0.5
    mu_salto: float = -0.05
    sigma_salto: float = 0.10


@dataclass
class ParametrosSeriesTemporais:
    """Parâmetros para séries temporais."""
    # ARIMA
    ordem_p_max: int = 5
    ordem_d_max: int = 2
    ordem_q_max: int = 5
    
    # GARCH
    ordem_garch_p: int = 1
    ordem_garch_q: int = 1
    
    # Wavelets
    wavelet_tipo: str = "db4"  # Daubechies 4
    nivel_decomposicao: int = 4


@dataclass 
class ParametrosEstatistica:
    """Parâmetros estatísticos."""
    nivel_confianca: float = 0.95
    janela_valor_em_risco: int = 252
    taxa_livre_risco: float = 0.13  # SELIC ~13%
    
    # Bayesiana
    num_iteracoes_mcmc: int = 5000
    burn_in: int = 1000


@dataclass
class ParametrosPortfolio:
    """Parâmetros de otimização de portfólio."""
    num_ativos: int = 5
    retorno_alvo: float = 0.15
    restricao_max_ativo: float = 0.40
    restricao_min_ativo: float = 0.05


@dataclass
class ParametrosVisualizacao:
    """Parâmetros de visualização."""
    largura_figura: int = 14
    altura_figura: int = 10
    dpi: int = 150
    estilo: str = "seaborn-v0_8-darkgrid"
    paleta_cores: List[str] = field(default_factory=lambda: [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
        '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'
    ])


@dataclass
class AtivoBrasileiro:
    """Representa um ativo brasileiro."""
    codigo: str
    nome: str
    setor: str
    preco_inicial: float
    volatilidade: float
    beta: float


class AtivosBrasil:
    """Ativos da bolsa brasileira para simulação."""
    
    ATIVOS = [
        AtivoBrasileiro("PETR4", "Petrobras PN", "Petróleo", 35.00, 0.35, 1.2),
        AtivoBrasileiro("VALE3", "Vale ON", "Mineração", 68.00, 0.30, 1.1),
        AtivoBrasileiro("ITUB4", "Itaú Unibanco PN", "Financeiro", 32.00, 0.25, 0.9),
        AtivoBrasileiro("BBDC4", "Bradesco PN", "Financeiro", 14.00, 0.28, 1.0),
        AtivoBrasileiro("ABEV3", "Ambev ON", "Bebidas", 12.00, 0.22, 0.6),
        AtivoBrasileiro("WEGE3", "Weg ON", "Industrial", 45.00, 0.28, 0.8),
        AtivoBrasileiro("MGLU3", "Magazine Luiza ON", "Varejo", 2.50, 0.55, 1.8),
        AtivoBrasileiro("RENT3", "Localiza ON", "Aluguel Carros", 48.00, 0.32, 1.1),
        AtivoBrasileiro("B3SA3", "B3 ON", "Bolsa", 12.00, 0.30, 1.3),
        AtivoBrasileiro("SUZB3", "Suzano ON", "Papel e Celulose", 55.00, 0.28, 0.9),
    ]
    
    @classmethod
    def obter_ativo(cls, codigo: str) -> AtivoBrasileiro:
        for ativo in cls.ATIVOS:
            if ativo.codigo == codigo:
                return ativo
        raise ValueError(f"Ativo {codigo} não encontrado")
    
    @classmethod
    def obter_todos(cls) -> List[AtivoBrasileiro]:
        return cls.ATIVOS
    
    @classmethod
    def obter_matriz_correlacao(cls) -> np.ndarray:
        """Matriz de correlação aproximada entre ativos."""
        n = len(cls.ATIVOS)
        corr = np.eye(n)
        # Correlações aproximadas
        correlacoes = {
            (0, 1): 0.45,  # PETR4-VALE3
            (0, 8): 0.35,  # PETR4-B3SA3
            (1, 9): 0.30,  # VALE3-SUZB3
            (2, 3): 0.75,  # ITUB4-BBDC4
            (2, 8): 0.55,  # ITUB4-B3SA3
            (3, 8): 0.50,  # BBDC4-B3SA3
            (4, 5): 0.20,  # ABEV3-WEGE3
            (6, 7): 0.35,  # MGLU3-RENT3
        }
        for (i, j), c in correlacoes.items():
            corr[i, j] = c
            corr[j, i] = c
        return corr


# Instâncias globais
PARAMS_GERAIS = ParametrosGerais()
PARAMS_TEORIA_NUMEROS = ParametrosTeoriaNumeros()
PARAMS_EQ_DIFERENCIAIS = ParametrosEquacoesDiferenciais()
PARAMS_SERIES_TEMPORAIS = ParametrosSeriesTemporais()
PARAMS_ESTATISTICA = ParametrosEstatistica()
PARAMS_PORTFOLIO = ParametrosPortfolio()
PARAMS_VISUALIZACAO = ParametrosVisualizacao()
