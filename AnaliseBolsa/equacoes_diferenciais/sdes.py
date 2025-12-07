"""
Módulo de Equações Diferenciais Estocásticas (SDEs)
Autor: Luiz Tiago Wilcke
Data: 2025-12-07

Implementa modelos fundamentais para previsão de preços:
- Movimento Browniano Geométrico (GBM)
- Ornstein-Uhlenbeck (OU) - Reversão à média
- Cox-Ingersoll-Ross (CIR) - Taxas de juros
- Modelo de Heston - Volatilidade estocástica
- Merton Jump-Diffusion - Saltos
"""

import numpy as np
from typing import Tuple, List, Callable
from dataclasses import dataclass


@dataclass
class ResultadoSDE:
    """Resultado de simulação de SDE."""
    tempos: np.ndarray
    trajetorias: np.ndarray  # (n_simulacoes, n_passos)
    media: np.ndarray
    desvio_padrao: np.ndarray
    percentil_5: np.ndarray
    percentil_95: np.ndarray


class MovimentoBrownianoGeometrico:
    """
    Movimento Browniano Geométrico (GBM) - Modelo Black-Scholes.
    
    dS = μ*S*dt + σ*S*dW
    
    Solução: S(t) = S0 * exp((μ - σ²/2)t + σ*W(t))
    
    Parâmetros:
    - μ (drift): Retorno esperado anualizado
    - σ (volatilidade): Desvio padrão anualizado dos retornos
    
    Aplicação: Modelo base para preços de ações.
    """
    
    def __init__(self, mu: float = 0.10, sigma: float = 0.25):
        """
        Args:
            mu: Drift (retorno esperado anual)
            sigma: Volatilidade anual
        """
        self.mu = mu
        self.sigma = sigma
    
    def simular(self, S0: float, T: float, n_passos: int, 
                n_simulacoes: int = 1000, semente: int = None) -> ResultadoSDE:
        """
        Simula trajetórias do GBM.
        
        Args:
            S0: Preço inicial
            T: Tempo total (em anos)
            n_passos: Número de passos temporais
            n_simulacoes: Número de trajetórias
            semente: Semente para reprodutibilidade
            
        Returns:
            ResultadoSDE com todas as trajetórias
        """
        if semente is not None:
            np.random.seed(semente)
        
        dt = T / n_passos
        tempos = np.linspace(0, T, n_passos + 1)
        
        # Gerar incrementos brownianos
        dW = np.random.normal(0, np.sqrt(dt), (n_simulacoes, n_passos))
        
        # Solução exata (não Euler, para evitar valores negativos)
        trajetorias = np.zeros((n_simulacoes, n_passos + 1))
        trajetorias[:, 0] = S0
        
        for i in range(n_passos):
            trajetorias[:, i + 1] = trajetorias[:, i] * np.exp(
                (self.mu - 0.5 * self.sigma**2) * dt + self.sigma * dW[:, i]
            )
        
        return ResultadoSDE(
            tempos=tempos,
            trajetorias=trajetorias,
            media=np.mean(trajetorias, axis=0),
            desvio_padrao=np.std(trajetorias, axis=0),
            percentil_5=np.percentile(trajetorias, 5, axis=0),
            percentil_95=np.percentile(trajetorias, 95, axis=0)
        )
    
    def prever(self, S0: float, horizonte_dias: int, 
               n_simulacoes: int = 10000) -> dict:
        """
        Faz previsão probabilística do preço.
        
        Args:
            S0: Preço atual
            horizonte_dias: Dias úteis para previsão
            n_simulacoes: Número de simulações
            
        Returns:
            Dicionário com previsões
        """
        T = horizonte_dias / 252  # Converter para anos
        resultado = self.simular(S0, T, horizonte_dias, n_simulacoes)
        
        preco_final = resultado.trajetorias[:, -1]
        
        return {
            'preco_inicial': S0,
            'horizonte_dias': horizonte_dias,
            'preco_medio_esperado': float(np.mean(preco_final)),
            'desvio_padrao': float(np.std(preco_final)),
            'percentil_5': float(np.percentile(preco_final, 5)),
            'percentil_25': float(np.percentile(preco_final, 25)),
            'mediana': float(np.percentile(preco_final, 50)),
            'percentil_75': float(np.percentile(preco_final, 75)),
            'percentil_95': float(np.percentile(preco_final, 95)),
            'prob_alta': float(np.mean(preco_final > S0)),
            'retorno_esperado_pct': float((np.mean(preco_final) / S0 - 1) * 100)
        }


class OrnsteinUhlenbeck:
    """
    Processo de Ornstein-Uhlenbeck - Reversão à média.
    
    dX = θ(μ - X)dt + σdW
    
    Parâmetros:
    - θ (theta): Velocidade de reversão
    - μ (mu): Nível de longo prazo
    - σ (sigma): Volatilidade
    
    Aplicação: Modelar spreads, taxas de juros, volatilidade.
    """
    
    def __init__(self, theta: float = 0.15, mu: float = 0.0, sigma: float = 0.20):
        """
        Args:
            theta: Velocidade de reversão à média
            mu: Média de longo prazo
            sigma: Volatilidade
        """
        self.theta = theta
        self.mu = mu
        self.sigma = sigma
    
    def simular(self, X0: float, T: float, n_passos: int,
                n_simulacoes: int = 1000, semente: int = None) -> ResultadoSDE:
        """Simula trajetórias do processo OU."""
        if semente is not None:
            np.random.seed(semente)
        
        dt = T / n_passos
        tempos = np.linspace(0, T, n_passos + 1)
        
        trajetorias = np.zeros((n_simulacoes, n_passos + 1))
        trajetorias[:, 0] = X0
        
        # Solução exata (discretização exata)
        exp_theta_dt = np.exp(-self.theta * dt)
        var_dt = (self.sigma**2 / (2 * self.theta)) * (1 - exp_theta_dt**2)
        std_dt = np.sqrt(var_dt)
        
        for i in range(n_passos):
            trajetorias[:, i + 1] = (
                self.mu + 
                (trajetorias[:, i] - self.mu) * exp_theta_dt +
                std_dt * np.random.normal(0, 1, n_simulacoes)
            )
        
        return ResultadoSDE(
            tempos=tempos,
            trajetorias=trajetorias,
            media=np.mean(trajetorias, axis=0),
            desvio_padrao=np.std(trajetorias, axis=0),
            percentil_5=np.percentile(trajetorias, 5, axis=0),
            percentil_95=np.percentile(trajetorias, 95, axis=0)
        )
    
    def meia_vida(self) -> float:
        """
        Meia-vida do processo: tempo para regressar 50% ao μ.
        
        t_1/2 = ln(2) / θ
        """
        return np.log(2) / self.theta
    
    def variancia_estacionaria(self) -> float:
        """
        Variância no estado estacionário.
        
        Var_∞ = σ² / (2θ)
        """
        return self.sigma**2 / (2 * self.theta)


class CoxIngersollRoss:
    """
    Modelo CIR para taxas de juros.
    
    dr = κ(θ - r)dt + σ√r dW
    
    Parâmetros:
    - κ (kappa): Velocidade de reversão
    - θ (theta): Taxa de longo prazo
    - σ (sigma): Volatilidade
    
    Condição de Feller: 2κθ > σ² (garante r > 0)
    
    Aplicação: Taxa SELIC, CDI, curva de juros.
    """
    
    def __init__(self, kappa: float = 0.5, theta: float = 0.13, sigma: float = 0.1):
        """
        Args:
            kappa: Velocidade de reversão
            theta: Taxa de longo prazo (ex: 13% = 0.13)
            sigma: Volatilidade
        """
        self.kappa = kappa
        self.theta = theta
        self.sigma = sigma
        
        # Verificar condição de Feller
        self.condicao_feller = 2 * kappa * theta > sigma**2
    
    def simular(self, r0: float, T: float, n_passos: int,
                n_simulacoes: int = 1000, semente: int = None) -> ResultadoSDE:
        """Simula trajetórias do processo CIR."""
        if semente is not None:
            np.random.seed(semente)
        
        dt = T / n_passos
        tempos = np.linspace(0, T, n_passos + 1)
        
        trajetorias = np.zeros((n_simulacoes, n_passos + 1))
        trajetorias[:, 0] = r0
        
        sqrt_dt = np.sqrt(dt)
        
        for i in range(n_passos):
            r = trajetorias[:, i]
            
            # Esquema de Milstein (melhor que Euler para √r)
            dW = np.random.normal(0, 1, n_simulacoes) * sqrt_dt
            
            # Garantir r >= 0 usando reflexão
            r_positivo = np.maximum(r, 0)
            sqrt_r = np.sqrt(r_positivo)
            
            dr = (self.kappa * (self.theta - r_positivo) * dt + 
                  self.sigma * sqrt_r * dW +
                  0.25 * self.sigma**2 * (dW**2 - dt))
            
            trajetorias[:, i + 1] = np.maximum(r + dr, 0)
        
        return ResultadoSDE(
            tempos=tempos,
            trajetorias=trajetorias,
            media=np.mean(trajetorias, axis=0),
            desvio_padrao=np.std(trajetorias, axis=0),
            percentil_5=np.percentile(trajetorias, 5, axis=0),
            percentil_95=np.percentile(trajetorias, 95, axis=0)
        )


class ModeloHeston:
    """
    Modelo de Heston - Volatilidade Estocástica.
    
    dS = μ*S*dt + √v*S*dW_S
    dv = κ(θ - v)dt + σ_v*√v*dW_v
    
    com Corr(dW_S, dW_v) = ρ
    
    Parâmetros:
    - μ: Drift do preço
    - κ (kappa): Velocidade de reversão da volatilidade
    - θ (theta): Volatilidade de longo prazo
    - σ_v: Vol of vol
    - ρ (rho): Correlação (tipicamente negativa)
    - v0: Variância inicial
    
    Aplicação: Captura smile de volatilidade implícita.
    """
    
    def __init__(self, mu: float = 0.05, kappa: float = 2.0, theta: float = 0.04,
                 sigma_v: float = 0.3, rho: float = -0.7, v0: float = 0.04):
        """
        Args:
            mu: Drift do preço
            kappa: Velocidade de reversão da vol
            theta: Vol² de longo prazo
            sigma_v: Volatilidade da volatilidade
            rho: Correlação preço-vol
            v0: Variância inicial
        """
        self.mu = mu
        self.kappa = kappa
        self.theta = theta
        self.sigma_v = sigma_v
        self.rho = rho
        self.v0 = v0
    
    def simular(self, S0: float, T: float, n_passos: int,
                n_simulacoes: int = 1000, semente: int = None) -> Tuple[ResultadoSDE, ResultadoSDE]:
        """
        Simula preço e volatilidade conjuntamente.
        
        Returns:
            (resultado_preco, resultado_vol)
        """
        if semente is not None:
            np.random.seed(semente)
        
        dt = T / n_passos
        tempos = np.linspace(0, T, n_passos + 1)
        sqrt_dt = np.sqrt(dt)
        
        S = np.zeros((n_simulacoes, n_passos + 1))
        v = np.zeros((n_simulacoes, n_passos + 1))
        S[:, 0] = S0
        v[:, 0] = self.v0
        
        for i in range(n_passos):
            # Gerar ruídos correlacionados
            Z1 = np.random.normal(0, 1, n_simulacoes)
            Z2 = np.random.normal(0, 1, n_simulacoes)
            
            dW_S = Z1 * sqrt_dt
            dW_v = (self.rho * Z1 + np.sqrt(1 - self.rho**2) * Z2) * sqrt_dt
            
            # Variância (com reflexão)
            v_atual = np.maximum(v[:, i], 0)
            sqrt_v = np.sqrt(v_atual)
            
            v[:, i + 1] = np.maximum(
                v_atual + self.kappa * (self.theta - v_atual) * dt + 
                self.sigma_v * sqrt_v * dW_v,
                0
            )
            
            # Preço
            S[:, i + 1] = S[:, i] * np.exp(
                (self.mu - 0.5 * v_atual) * dt + sqrt_v * dW_S
            )
        
        resultado_preco = ResultadoSDE(
            tempos=tempos,
            trajetorias=S,
            media=np.mean(S, axis=0),
            desvio_padrao=np.std(S, axis=0),
            percentil_5=np.percentile(S, 5, axis=0),
            percentil_95=np.percentile(S, 95, axis=0)
        )
        
        resultado_vol = ResultadoSDE(
            tempos=tempos,
            trajetorias=np.sqrt(v),  # Retornar volatilidade, não variância
            media=np.mean(np.sqrt(v), axis=0),
            desvio_padrao=np.std(np.sqrt(v), axis=0),
            percentil_5=np.percentile(np.sqrt(v), 5, axis=0),
            percentil_95=np.percentile(np.sqrt(v), 95, axis=0)
        )
        
        return resultado_preco, resultado_vol


class MertonJumpDiffusion:
    """
    Modelo de Merton - Difusão com Saltos.
    
    dS/S = μdt + σdW + (J-1)dN
    
    Onde:
    - dN: Processo de Poisson com intensidade λ
    - J: Multiplicador do salto, log(J) ~ N(μ_J, σ_J²)
    
    Aplicação: Modelar crashes e rallies súbitos.
    """
    
    def __init__(self, mu: float = 0.10, sigma: float = 0.20,
                 lambda_salto: float = 0.5, mu_salto: float = -0.05,
                 sigma_salto: float = 0.10):
        """
        Args:
            mu: Drift
            sigma: Volatilidade difusiva
            lambda_salto: Intensidade de saltos (por ano)
            mu_salto: Média do tamanho do salto (log)
            sigma_salto: Desvio do tamanho do salto
        """
        self.mu = mu
        self.sigma = sigma
        self.lambda_salto = lambda_salto
        self.mu_salto = mu_salto
        self.sigma_salto = sigma_salto
    
    def simular(self, S0: float, T: float, n_passos: int,
                n_simulacoes: int = 1000, semente: int = None) -> ResultadoSDE:
        """Simula trajetórias com saltos."""
        if semente is not None:
            np.random.seed(semente)
        
        dt = T / n_passos
        tempos = np.linspace(0, T, n_passos + 1)
        sqrt_dt = np.sqrt(dt)
        
        S = np.zeros((n_simulacoes, n_passos + 1))
        S[:, 0] = S0
        
        # Compensador para martingale
        k = np.exp(self.mu_salto + 0.5 * self.sigma_salto**2) - 1
        mu_comp = self.mu - self.lambda_salto * k
        
        for i in range(n_passos):
            # Componente difusiva
            dW = np.random.normal(0, sqrt_dt, n_simulacoes)
            
            # Número de saltos no intervalo dt (Poisson)
            n_saltos = np.random.poisson(self.lambda_salto * dt, n_simulacoes)
            
            # Tamanho total dos saltos
            salto_total = np.zeros(n_simulacoes)
            for j in range(n_simulacoes):
                if n_saltos[j] > 0:
                    saltos = np.random.normal(
                        self.mu_salto, self.sigma_salto, n_saltos[j]
                    )
                    salto_total[j] = np.sum(saltos)
            
            # Atualizar preço
            S[:, i + 1] = S[:, i] * np.exp(
                (mu_comp - 0.5 * self.sigma**2) * dt +
                self.sigma * dW +
                salto_total
            )
        
        return ResultadoSDE(
            tempos=tempos,
            trajetorias=S,
            media=np.mean(S, axis=0),
            desvio_padrao=np.std(S, axis=0),
            percentil_5=np.percentile(S, 5, axis=0),
            percentil_95=np.percentile(S, 95, axis=0)
        )
    
    def prever_com_saltos(self, S0: float, horizonte_dias: int,
                         n_simulacoes: int = 10000) -> dict:
        """
        Previsão probabilística incluindo possibilidade de saltos.
        """
        T = horizonte_dias / 252
        resultado = self.simular(S0, T, horizonte_dias, n_simulacoes)
        
        preco_final = resultado.trajetorias[:, -1]
        retornos = np.log(preco_final / S0)
        
        return {
            'preco_inicial': S0,
            'horizonte_dias': horizonte_dias,
            'preco_medio': float(np.mean(preco_final)),
            'preco_mediana': float(np.median(preco_final)),
            'percentil_1': float(np.percentile(preco_final, 1)),
            'percentil_5': float(np.percentile(preco_final, 5)),
            'percentil_95': float(np.percentile(preco_final, 95)),
            'percentil_99': float(np.percentile(preco_final, 99)),
            'prob_crash_10pct': float(np.mean(retornos < -0.10)),
            'prob_rally_10pct': float(np.mean(retornos > 0.10)),
            'curtose_retornos': float(
                np.mean((retornos - np.mean(retornos))**4) / 
                np.std(retornos)**4
            )
        }


class SDEMultivariada:
    """
    Sistema de SDEs correlacionadas para múltiplos ativos.
    
    dS_i = μ_i*S_i*dt + σ_i*S_i*dW_i
    
    com Corr(dW_i, dW_j) = ρ_ij
    """
    
    def __init__(self, mus: np.ndarray, sigmas: np.ndarray, 
                 matriz_correlacao: np.ndarray):
        """
        Args:
            mus: Vetor de drifts
            sigmas: Vetor de volatilidades
            matriz_correlacao: Matriz de correlação
        """
        self.n_ativos = len(mus)
        self.mus = mus
        self.sigmas = sigmas
        self.correlacao = matriz_correlacao
        
        # Decomposição de Cholesky para correlação
        self.L = np.linalg.cholesky(matriz_correlacao)
    
    def simular(self, S0: np.ndarray, T: float, n_passos: int,
                n_simulacoes: int = 1000, semente: int = None) -> List[ResultadoSDE]:
        """
        Simula todos os ativos correlacionados.
        
        Returns:
            Lista de ResultadoSDE para cada ativo
        """
        if semente is not None:
            np.random.seed(semente)
        
        dt = T / n_passos
        tempos = np.linspace(0, T, n_passos + 1)
        sqrt_dt = np.sqrt(dt)
        
        # Preços: (n_ativos, n_simulacoes, n_passos + 1)
        S = np.zeros((self.n_ativos, n_simulacoes, n_passos + 1))
        S[:, :, 0] = S0.reshape(-1, 1)
        
        for t in range(n_passos):
            # Ruídos independentes
            Z = np.random.normal(0, 1, (self.n_ativos, n_simulacoes))
            
            # Correlacionar usando Cholesky
            dW = self.L @ Z * sqrt_dt
            
            for i in range(self.n_ativos):
                S[i, :, t + 1] = S[i, :, t] * np.exp(
                    (self.mus[i] - 0.5 * self.sigmas[i]**2) * dt +
                    self.sigmas[i] * dW[i]
                )
        
        resultados = []
        for i in range(self.n_ativos):
            resultados.append(ResultadoSDE(
                tempos=tempos,
                trajetorias=S[i],
                media=np.mean(S[i], axis=0),
                desvio_padrao=np.std(S[i], axis=0),
                percentil_5=np.percentile(S[i], 5, axis=0),
                percentil_95=np.percentile(S[i], 95, axis=0)
            ))
        
        return resultados
