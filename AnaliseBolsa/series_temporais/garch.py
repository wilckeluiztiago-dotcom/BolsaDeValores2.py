"""
Modelo GARCH para Volatilidade
Autor: Luiz Tiago Wilcke
Data: 2025-12-07

Implementa:
- GARCH(p,q) padrão
- EGARCH assimétrico
- Previsão de volatilidade
"""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass
from scipy.optimize import minimize


@dataclass
class ResultadoGARCH:
    """Resultado do ajuste GARCH."""
    tipo: str  # 'GARCH' ou 'EGARCH'
    ordem: Tuple[int, int]  # (p, q)
    omega: float
    alpha: np.ndarray  # Coeficientes ARCH
    beta: np.ndarray  # Coeficientes GARCH
    gamma: np.ndarray  # Coeficientes de assimetria (EGARCH)
    log_verossimilhanca: float
    variancia_condicional: np.ndarray
    residuos_padronizados: np.ndarray
    persistencia: float


@dataclass
class PrevisaoVolatilidade:
    """Previsão de volatilidade."""
    passos: int
    volatilidade: np.ndarray
    variancia: np.ndarray
    volatilidade_longo_prazo: float


class ModeloGARCH:
    """
    Modelo GARCH(p,q) - Generalized AutoRegressive Conditional Heteroskedasticity.
    
    σ²_t = ω + Σαᵢε²_{t-i} + Σβⱼσ²_{t-j}
    
    Onde:
    - σ²_t: Variância condicional no tempo t
    - ε_t = σ_t * z_t (z_t ~ N(0,1))
    - ω > 0: Constante
    - αᵢ ≥ 0: Coeficientes ARCH
    - βⱼ ≥ 0: Coeficientes GARCH
    - Condição de estacionariedade: Σαᵢ + Σβⱼ < 1
    """
    
    def __init__(self, p: int = 1, q: int = 1):
        """
        Args:
            p: Ordem ARCH (α)
            q: Ordem GARCH (β)
        """
        self.p = p
        self.q = q
        
        self.omega: float = None
        self.alpha: np.ndarray = None
        self.beta: np.ndarray = None
        
        self.retornos: np.ndarray = None
        self.resultado: ResultadoGARCH = None
    
    def _log_verossimilhanca(self, params: np.ndarray, retornos: np.ndarray) -> float:
        """
        Calcula log-verossimilhança negativa.
        
        Args:
            params: [ω, α₁,...,α_p, β₁,...,β_q]
            retornos: Série de retornos
        """
        n = len(retornos)
        
        omega = params[0]
        alpha = params[1:1+self.p]
        beta = params[1+self.p:1+self.p+self.q]
        
        # Verificar restrições
        if omega <= 0 or np.any(alpha < 0) or np.any(beta < 0):
            return 1e10
        if np.sum(alpha) + np.sum(beta) >= 1:
            return 1e10
        
        # Variância incondicional
        sigma2_inf = omega / (1 - np.sum(alpha) - np.sum(beta))
        
        # Calcular variância condicional
        sigma2 = np.zeros(n)
        sigma2[:max(self.p, self.q)] = sigma2_inf
        
        for t in range(max(self.p, self.q), n):
            sigma2[t] = omega
            
            for i in range(self.p):
                if t - i - 1 >= 0:
                    sigma2[t] += alpha[i] * retornos[t-i-1]**2
            
            for j in range(self.q):
                if t - j - 1 >= 0:
                    sigma2[t] += beta[j] * sigma2[t-j-1]
        
        # Garantir positividade
        sigma2 = np.maximum(sigma2, 1e-10)
        
        # Log-verossimilhança Gaussiana
        ll = -0.5 * np.sum(np.log(2 * np.pi * sigma2) + retornos**2 / sigma2)
        
        return -ll
    
    def ajustar(self, retornos: np.ndarray) -> ResultadoGARCH:
        """
        Ajusta modelo GARCH aos retornos.
        
        Args:
            retornos: Série de retornos (não preços!)
            
        Returns:
            ResultadoGARCH
        """
        self.retornos = retornos
        n = len(retornos)
        
        # Parâmetros iniciais
        var_amostral = np.var(retornos)
        
        omega_init = var_amostral * 0.1
        alpha_init = np.full(self.p, 0.05)
        beta_init = np.full(self.q, 0.85 / self.q)
        
        params_iniciais = np.concatenate([[omega_init], alpha_init, beta_init])
        
        # Limites
        bounds = [(1e-8, var_amostral * 10)]  # ω
        bounds += [(1e-8, 0.5)] * self.p  # α
        bounds += [(1e-8, 0.99)] * self.q  # β
        
        # Otimizar
        resultado_opt = minimize(
            self._log_verossimilhanca,
            params_iniciais,
            args=(retornos,),
            method='L-BFGS-B',
            bounds=bounds
        )
        
        params = resultado_opt.x
        
        self.omega = params[0]
        self.alpha = params[1:1+self.p]
        self.beta = params[1+self.p:1+self.p+self.q]
        
        # Recalcular variância condicional
        sigma2_inf = self.omega / (1 - np.sum(self.alpha) - np.sum(self.beta))
        sigma2 = np.zeros(n)
        sigma2[:max(self.p, self.q)] = sigma2_inf
        
        for t in range(max(self.p, self.q), n):
            sigma2[t] = self.omega
            for i in range(self.p):
                if t - i - 1 >= 0:
                    sigma2[t] += self.alpha[i] * retornos[t-i-1]**2
            for j in range(self.q):
                if t - j - 1 >= 0:
                    sigma2[t] += self.beta[j] * sigma2[t-j-1]
        
        sigma2 = np.maximum(sigma2, 1e-10)
        residuos_std = retornos / np.sqrt(sigma2)
        
        self.resultado = ResultadoGARCH(
            tipo='GARCH',
            ordem=(self.p, self.q),
            omega=self.omega,
            alpha=self.alpha,
            beta=self.beta,
            gamma=np.array([]),
            log_verossimilhanca=-resultado_opt.fun,
            variancia_condicional=sigma2,
            residuos_padronizados=residuos_std,
            persistencia=float(np.sum(self.alpha) + np.sum(self.beta))
        )
        
        return self.resultado
    
    def prever(self, passos: int) -> PrevisaoVolatilidade:
        """
        Prevê volatilidade futura.
        
        Args:
            passos: Horizonte de previsão
            
        Returns:
            PrevisaoVolatilidade
        """
        if self.resultado is None:
            raise ValueError("Modelo não ajustado.")
        
        # Variância de longo prazo
        sigma2_lp = self.omega / (1 - np.sum(self.alpha) - np.sum(self.beta))
        
        # Último valor observado
        sigma2_ultimo = self.resultado.variancia_condicional[-1]
        eps2_ultimo = self.retornos[-1]**2
        
        previsao_var = np.zeros(passos)
        
        for h in range(passos):
            if h == 0:
                # Um passo à frente
                previsao_var[h] = (self.omega + 
                                   np.sum(self.alpha) * eps2_ultimo +
                                   np.sum(self.beta) * sigma2_ultimo)
            else:
                # h passos à frente - converge para var incondicional
                persistencia = np.sum(self.alpha) + np.sum(self.beta)
                previsao_var[h] = sigma2_lp + (persistencia ** h) * (previsao_var[0] - sigma2_lp)
        
        return PrevisaoVolatilidade(
            passos=passos,
            volatilidade=np.sqrt(previsao_var),
            variancia=previsao_var,
            volatilidade_longo_prazo=np.sqrt(sigma2_lp)
        )


class ModeloEGARCH:
    """
    Modelo EGARCH - Exponential GARCH (Nelson, 1991).
    
    Captura efeito de alavancagem (assimetria):
    Más notícias aumentam volatilidade mais que boas notícias.
    
    log(σ²_t) = ω + Σαᵢ[|z_{t-i}| - E|z|] + Σγᵢz_{t-i} + Σβⱼlog(σ²_{t-j})
    
    Onde:
    - z_t = ε_t/σ_t (resíduos padronizados)
    - γ captura assimetria (γ < 0 = efeito alavancagem)
    """
    
    def __init__(self, p: int = 1, q: int = 1):
        """
        Args:
            p: Ordem ARCH
            q: Ordem GARCH
        """
        self.p = p
        self.q = q
        
        self.omega: float = None
        self.alpha: np.ndarray = None
        self.gamma: np.ndarray = None
        self.beta: np.ndarray = None
        
        self.retornos: np.ndarray = None
        self.resultado: ResultadoGARCH = None
    
    def _log_verossimilhanca(self, params: np.ndarray, retornos: np.ndarray) -> float:
        """Calcula log-verossimilhança negativa do EGARCH."""
        n = len(retornos)
        
        omega = params[0]
        alpha = params[1:1+self.p]
        gamma = params[1+self.p:1+2*self.p]
        beta = params[1+2*self.p:1+2*self.p+self.q]
        
        # E[|z|] para z ~ N(0,1)
        E_abs_z = np.sqrt(2 / np.pi)
        
        # Inicialização
        log_sigma2_init = np.log(np.var(retornos))
        log_sigma2 = np.zeros(n)
        log_sigma2[:max(self.p, self.q)] = log_sigma2_init
        
        z = np.zeros(n)
        
        for t in range(max(self.p, self.q), n):
            log_sigma2[t] = omega
            
            for i in range(self.p):
                if t - i - 1 >= 0:
                    z_prev = z[t-i-1]
                    log_sigma2[t] += alpha[i] * (np.abs(z_prev) - E_abs_z)
                    log_sigma2[t] += gamma[i] * z_prev
            
            for j in range(self.q):
                if t - j - 1 >= 0:
                    log_sigma2[t] += beta[j] * log_sigma2[t-j-1]
            
            sigma_t = np.exp(0.5 * log_sigma2[t])
            z[t] = retornos[t] / sigma_t if sigma_t > 1e-10 else 0
        
        sigma2 = np.exp(log_sigma2)
        sigma2 = np.maximum(sigma2, 1e-10)
        
        ll = -0.5 * np.sum(np.log(2 * np.pi * sigma2) + retornos**2 / sigma2)
        
        return -ll
    
    def ajustar(self, retornos: np.ndarray) -> ResultadoGARCH:
        """
        Ajusta modelo EGARCH.
        
        Args:
            retornos: Série de retornos
            
        Returns:
            ResultadoGARCH
        """
        self.retornos = retornos
        n = len(retornos)
        
        # Parâmetros iniciais
        log_var = np.log(np.var(retornos))
        
        omega_init = log_var * 0.1
        alpha_init = np.full(self.p, 0.1)
        gamma_init = np.full(self.p, -0.05)  # Efeito alavancagem típico
        beta_init = np.full(self.q, 0.9 / self.q)
        
        params_iniciais = np.concatenate([[omega_init], alpha_init, gamma_init, beta_init])
        
        # Limites (EGARCH não precisa de restrições de positividade)
        bounds = [(None, None)]  # ω
        bounds += [(0, 1)] * self.p  # α
        bounds += [(-1, 1)] * self.p  # γ  
        bounds += [(-0.999, 0.999)] * self.q  # β
        
        resultado_opt = minimize(
            self._log_verossimilhanca,
            params_iniciais,
            args=(retornos,),
            method='L-BFGS-B',
            bounds=bounds
        )
        
        params = resultado_opt.x
        
        self.omega = params[0]
        self.alpha = params[1:1+self.p]
        self.gamma = params[1+self.p:1+2*self.p]
        self.beta = params[1+2*self.p:1+2*self.p+self.q]
        
        # Recalcular variância
        E_abs_z = np.sqrt(2 / np.pi)
        log_sigma2_init = np.log(np.var(retornos))
        log_sigma2 = np.zeros(n)
        log_sigma2[:max(self.p, self.q)] = log_sigma2_init
        z = np.zeros(n)
        
        for t in range(max(self.p, self.q), n):
            log_sigma2[t] = self.omega
            for i in range(self.p):
                if t - i - 1 >= 0:
                    log_sigma2[t] += self.alpha[i] * (np.abs(z[t-i-1]) - E_abs_z)
                    log_sigma2[t] += self.gamma[i] * z[t-i-1]
            for j in range(self.q):
                if t - j - 1 >= 0:
                    log_sigma2[t] += self.beta[j] * log_sigma2[t-j-1]
            
            sigma_t = np.exp(0.5 * log_sigma2[t])
            z[t] = retornos[t] / sigma_t if sigma_t > 1e-10 else 0
        
        sigma2 = np.exp(log_sigma2)
        
        self.resultado = ResultadoGARCH(
            tipo='EGARCH',
            ordem=(self.p, self.q),
            omega=self.omega,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            log_verossimilhanca=-resultado_opt.fun,
            variancia_condicional=sigma2,
            residuos_padronizados=z,
            persistencia=float(np.sum(self.beta))
        )
        
        return self.resultado


class CalculadorVolatilidade:
    """Calcula diferentes medidas de volatilidade."""
    
    @staticmethod
    def volatilidade_historica(retornos: np.ndarray, janela: int = 21) -> np.ndarray:
        """
        Volatilidade histórica (rolling std).
        
        Args:
            retornos: Série de retornos
            janela: Tamanho da janela (21 = ~1 mês)
            
        Returns:
            Série de volatilidade anualizada
        """
        n = len(retornos)
        vol = np.zeros(n)
        
        for i in range(janela - 1, n):
            vol[i] = np.std(retornos[i-janela+1:i+1]) * np.sqrt(252)
        
        vol[:janela-1] = vol[janela-1]
        return vol
    
    @staticmethod
    def volatilidade_parkinson(high: np.ndarray, low: np.ndarray) -> np.ndarray:
        """
        Volatilidade de Parkinson (range-based).
        
        Usa máximo e mínimo diários para estimativa mais eficiente.
        """
        log_range = np.log(high / low)
        return np.sqrt(log_range**2 / (4 * np.log(2))) * np.sqrt(252)
    
    @staticmethod
    def volatilidade_garman_klass(open_: np.ndarray, high: np.ndarray,
                                   low: np.ndarray, close: np.ndarray) -> np.ndarray:
        """
        Volatilidade de Garman-Klass (OHLC-based).
        
        Usa todos os preços OHLC para estimativa mais eficiente.
        """
        log_hl = np.log(high / low)
        log_co = np.log(close / open_)
        
        var_gk = 0.5 * log_hl**2 - (2 * np.log(2) - 1) * log_co**2
        
        return np.sqrt(var_gk * 252)
