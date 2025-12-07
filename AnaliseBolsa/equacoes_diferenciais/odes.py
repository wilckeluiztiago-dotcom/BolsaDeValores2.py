"""
Módulo de Equações Diferenciais Ordinárias (ODEs)
Autor: Luiz Tiago Wilcke
Data: 2025-12-07

Implementa:
- Oscilador não-linear para ciclos de mercado
- Sistema Lotka-Volterra para competição entre ativos
- Modelo de crescimento logístico
- Sistemas caóticos (Lorenz adaptado)
"""

import numpy as np
from typing import Callable, Tuple, List
from dataclasses import dataclass


@dataclass
class SistemaODE:
    """Estrutura base para sistemas de ODEs."""
    nome: str
    dim: int
    derivadas: Callable[[float, np.ndarray], np.ndarray]
    estado_inicial: np.ndarray
    parametros: dict


class OsciladorMercado:
    """
    Oscilador não-linear para modelar ciclos de mercado.
    
    Equação de Van der Pol modificada:
    d²P/dt² - μ(1 - P²)dP/dt + ω²P = F(t)
    
    Onde:
    - P: Preço normalizado
    - μ: Parâmetro de não-linearidade (magnitude dos ciclos)
    - ω: Frequência natural
    - F(t): Forçamento externo
    """
    
    def __init__(self, mu: float = 1.0, omega: float = 0.1, amplitude_forcamento: float = 0.0):
        """
        Args:
            mu: Parâmetro de não-linearidade
            omega: Frequência natural
            amplitude_forcamento: Amplitude do forçamento externo
        """
        self.mu = mu
        self.omega = omega
        self.amplitude_forcamento = amplitude_forcamento
    
    def derivadas(self, t: float, estado: np.ndarray) -> np.ndarray:
        """
        Calcula derivadas do sistema.
        
        Estado: [P, dP/dt]
        
        Args:
            t: Tempo
            estado: [posição, velocidade]
            
        Returns:
            [velocidade, aceleração]
        """
        P, V = estado
        
        # Forçamento externo (pode representar eventos macro)
        F = self.amplitude_forcamento * np.sin(0.05 * t)
        
        dP_dt = V
        dV_dt = self.mu * (1 - P**2) * V - (self.omega**2) * P + F
        
        return np.array([dP_dt, dV_dt])
    
    def criar_sistema(self, P0: float = 0.1, V0: float = 0.0) -> SistemaODE:
        """Cria sistema ODE completo."""
        return SistemaODE(
            nome="Oscilador de Mercado (Van der Pol)",
            dim=2,
            derivadas=self.derivadas,
            estado_inicial=np.array([P0, V0]),
            parametros={'mu': self.mu, 'omega': self.omega}
        )


class SistemaLotkaVolterra:
    """
    Sistema Lotka-Volterra para competição entre ativos/setores.
    
    Modelo Presa-Predador adaptado:
    dA/dt = α*A - β*A*B     (Ativo A cresce, é "consumido" por B)
    dB/dt = δ*A*B - γ*B     (Ativo B cresce com A, decai naturalmente)
    
    Interpretação: 
    - Setor A em expansão atrai capital de B
    - Quando A satura, capital migra para B
    """
    
    def __init__(self, alfa: float = 0.1, beta: float = 0.02, 
                 gama: float = 0.3, delta: float = 0.01):
        """
        Args:
            alfa: Taxa de crescimento natural de A
            beta: Taxa de predação de B sobre A
            gama: Taxa de decaimento de B
            delta: Eficiência de conversão de A em B
        """
        self.alfa = alfa
        self.beta = beta
        self.gama = gama
        self.delta = delta
    
    def derivadas(self, t: float, estado: np.ndarray) -> np.ndarray:
        """
        Calcula derivadas do sistema.
        
        Estado: [A, B]
        """
        A, B = estado
        
        dA_dt = self.alfa * A - self.beta * A * B
        dB_dt = self.delta * A * B - self.gama * B
        
        return np.array([dA_dt, dB_dt])
    
    def pontos_equilibrio(self) -> List[np.ndarray]:
        """
        Calcula pontos de equilíbrio do sistema.
        
        1. (0, 0) - Trivial (instável)
        2. (γ/δ, α/β) - Equilíbrio não-trivial
        """
        return [
            np.array([0.0, 0.0]),
            np.array([self.gama / self.delta, self.alfa / self.beta])
        ]
    
    def criar_sistema(self, A0: float = 10.0, B0: float = 5.0) -> SistemaODE:
        """Cria sistema ODE completo."""
        return SistemaODE(
            nome="Lotka-Volterra (Competição de Ativos)",
            dim=2,
            derivadas=self.derivadas,
            estado_inicial=np.array([A0, B0]),
            parametros={
                'alfa': self.alfa, 'beta': self.beta,
                'gama': self.gama, 'delta': self.delta
            }
        )


class CrescimentoLogistico:
    """
    Modelo de crescimento logístico para preços/capitalização.
    
    dP/dt = r * P * (1 - P/K)
    
    Onde:
    - P: Preço ou capitalização
    - r: Taxa de crescimento
    - K: Capacidade de suporte (teto de mercado)
    """
    
    def __init__(self, taxa_crescimento: float = 0.05, capacidade: float = 100.0):
        """
        Args:
            taxa_crescimento: r - taxa de crescimento
            capacidade: K - capacidade de suporte
        """
        self.r = taxa_crescimento
        self.K = capacidade
    
    def derivadas(self, t: float, estado: np.ndarray) -> np.ndarray:
        """Derivada do crescimento logístico."""
        P = estado[0]
        dP_dt = self.r * P * (1 - P / self.K)
        return np.array([dP_dt])
    
    def solucao_analitica(self, P0: float, t: np.ndarray) -> np.ndarray:
        """
        Solução analítica: P(t) = K / (1 + (K/P0 - 1)*exp(-r*t))
        """
        return self.K / (1 + (self.K / P0 - 1) * np.exp(-self.r * t))
    
    def tempo_meia_capacidade(self, P0: float) -> float:
        """Tempo para atingir K/2 a partir de P0."""
        if P0 >= self.K / 2:
            return 0.0
        return np.log((self.K - P0) / P0) / self.r


class SistemaLorenzFinanceiro:
    """
    Sistema de Lorenz adaptado para finanças.
    
    Modelo caótico que captura:
    - Dependência sensível a condições iniciais
    - Atratores estranhos (regimes de mercado)
    
    dx/dt = σ(y - x)      # Diferença de momentum
    dy/dt = x(ρ - z) - y  # Feedback do mercado
    dz/dt = xy - βz       # Amortecimento
    """
    
    def __init__(self, sigma: float = 10.0, rho: float = 28.0, beta: float = 8/3):
        """
        Parâmetros clássicos de Lorenz para regime caótico.
        
        Args:
            sigma: Taxa de relaxação
            rho: Parâmetro de controle (bifurcação em ρ ≈ 24.74)
            beta: Razão geométrica
        """
        self.sigma = sigma
        self.rho = rho
        self.beta = beta
    
    def derivadas(self, t: float, estado: np.ndarray) -> np.ndarray:
        """Calcula derivadas do sistema de Lorenz."""
        x, y, z = estado
        
        dx_dt = self.sigma * (y - x)
        dy_dt = x * (self.rho - z) - y
        dz_dt = x * y - self.beta * z
        
        return np.array([dx_dt, dy_dt, dz_dt])
    
    def expoente_lyapunov(self, trajetoria: np.ndarray, dt: float) -> float:
        """
        Estima maior expoente de Lyapunov (medida de caos).
        
        λ > 0 indica comportamento caótico.
        
        Args:
            trajetoria: Trajetória do sistema
            dt: Passo temporal
        """
        n = len(trajetoria)
        if n < 100:
            return 0.0
        
        perturbacao = 1e-8
        soma_log = 0.0
        
        for i in range(0, n - 1, 10):
            # Diferença entre pontos adjacentes
            if i + 1 < n:
                delta = np.linalg.norm(trajetoria[i+1] - trajetoria[i])
                if delta > 0:
                    soma_log += np.log(delta / perturbacao)
        
        return soma_log / (n * dt)
    
    def criar_sistema(self, x0: float = 1.0, y0: float = 1.0, z0: float = 1.0) -> SistemaODE:
        """Cria sistema ODE completo."""
        return SistemaODE(
            nome="Lorenz Financeiro",
            dim=3,
            derivadas=self.derivadas,
            estado_inicial=np.array([x0, y0, z0]),
            parametros={'sigma': self.sigma, 'rho': self.rho, 'beta': self.beta}
        )


class ModeloPrecosAcoplados:
    """
    Sistema de preços acoplados para múltiplos ativos.
    
    Similar ao ModeloImoveis, mas para ações da B3.
    
    dPi/dt = αi(Fi - Pi) + Σj βij(Pj - Pi) + ηi
    
    Onde:
    - Pi: Preço do ativo i
    - Fi: Valor fundamental do ativo i
    - βij: Acoplamento entre ativos i e j
    - ηi: Termo de ruído
    """
    
    def __init__(self, n_ativos: int = 5, matriz_acoplamento: np.ndarray = None):
        """
        Args:
            n_ativos: Número de ativos
            matriz_acoplamento: Matriz β de acoplamentos (n x n)
        """
        self.n_ativos = n_ativos
        
        if matriz_acoplamento is None:
            # Criar matriz de acoplamento baseada em correlações
            self.beta = np.random.uniform(0.01, 0.05, (n_ativos, n_ativos))
            np.fill_diagonal(self.beta, 0)
        else:
            self.beta = matriz_acoplamento
        
        # Taxas de reversão à média
        self.alfa = np.random.uniform(0.05, 0.15, n_ativos)
        
        # Valores fundamentais (podem ser atualizados)
        self.fundamentais = np.ones(n_ativos) * 100
    
    def definir_fundamentais(self, valores: np.ndarray):
        """Define valores fundamentais dos ativos."""
        self.fundamentais = valores
    
    def derivadas(self, t: float, estado: np.ndarray) -> np.ndarray:
        """
        Calcula derivadas para todos os ativos.
        
        Args:
            t: Tempo
            estado: Vetor de preços [P1, P2, ..., Pn]
        """
        derivs = np.zeros(self.n_ativos)
        
        for i in range(self.n_ativos):
            # Reversão ao fundamental
            termo_fundamental = self.alfa[i] * (self.fundamentais[i] - estado[i])
            
            # Acoplamento com outros ativos
            termo_acoplamento = sum(
                self.beta[i, j] * (estado[j] - estado[i])
                for j in range(self.n_ativos) if j != i
            )
            
            derivs[i] = termo_fundamental + termo_acoplamento
        
        return derivs
    
    def matriz_jacobiana(self, estado: np.ndarray) -> np.ndarray:
        """
        Calcula matriz Jacobiana do sistema.
        
        J[i,j] = ∂(dPi/dt)/∂Pj
        """
        J = np.zeros((self.n_ativos, self.n_ativos))
        
        for i in range(self.n_ativos):
            for j in range(self.n_ativos):
                if i == j:
                    J[i, j] = -self.alfa[i] - sum(self.beta[i, k] for k in range(self.n_ativos) if k != i)
                else:
                    J[i, j] = self.beta[i, j]
        
        return J
    
    def analisar_estabilidade(self, estado: np.ndarray) -> dict:
        """
        Analisa estabilidade do sistema nos preços atuais.
        
        Returns:
            Autovalores e classificação de estabilidade
        """
        J = self.matriz_jacobiana(estado)
        autovalores = np.linalg.eigvals(J)
        
        partes_reais = np.real(autovalores)
        
        if np.all(partes_reais < 0):
            estabilidade = "estável"
        elif np.all(partes_reais > 0):
            estabilidade = "instável"
        else:
            estabilidade = "sela"
        
        return {
            'autovalores': autovalores,
            'partes_reais': partes_reais,
            'estabilidade': estabilidade,
            'jacobiana': J
        }
