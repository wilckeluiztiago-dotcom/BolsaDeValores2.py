"""
Modelo ARIMA para Séries Temporais
Autor: Luiz Tiago Wilcke
Data: 2025-12-07

Implementa:
- ARIMA(p,d,q) completo
- Seleção automática de ordem via AIC/BIC
- Previsão com intervalos de confiança
"""

import numpy as np
from typing import Tuple, List, Optional
from dataclasses import dataclass
from scipy.optimize import minimize
from scipy.stats import norm


@dataclass
class ResultadoARIMA:
    """Resultado do ajuste ARIMA."""
    ordem: Tuple[int, int, int]  # (p, d, q)
    coef_ar: np.ndarray
    coef_ma: np.ndarray
    constante: float
    sigma2: float
    log_verossimilhanca: float
    aic: float
    bic: float
    residuos: np.ndarray
    valores_ajustados: np.ndarray


@dataclass
class PrevisaoARIMA:
    """Previsão do modelo ARIMA."""
    passos: int
    previsao: np.ndarray
    intervalo_inferior: np.ndarray
    intervalo_superior: np.ndarray
    nivel_confianca: float


class ModeloARIMA:
    """
    Modelo ARIMA(p,d,q) - AutoRegressive Integrated Moving Average.
    
    Y_t = c + φ₁Y_{t-1} + ... + φ_pY_{t-p} + ε_t + θ₁ε_{t-1} + ... + θ_qε_{t-q}
    
    Onde:
    - p: Ordem autoregressiva
    - d: Grau de diferenciação
    - q: Ordem de média móvel
    - c: Constante
    - φ: Coeficientes AR
    - θ: Coeficientes MA
    - ε: Ruído branco
    """
    
    def __init__(self, p: int = 1, d: int = 1, q: int = 1):
        """
        Args:
            p: Ordem AR
            d: Diferenciação
            q: Ordem MA
        """
        self.p = p
        self.d = d
        self.q = q
        
        self.coef_ar: np.ndarray = None
        self.coef_ma: np.ndarray = None
        self.constante: float = 0.0
        self.sigma2: float = 1.0
        
        self.serie_original: np.ndarray = None
        self.serie_diferenciada: np.ndarray = None
        self.resultado: ResultadoARIMA = None
    
    def diferenciar(self, serie: np.ndarray, d: int = None) -> np.ndarray:
        """Aplica diferenciação d vezes à série."""
        if d is None:
            d = self.d
        
        resultado = serie.copy()
        for _ in range(d):
            resultado = np.diff(resultado)
        
        return resultado
    
    def integrar(self, serie_diff: np.ndarray, valores_iniciais: np.ndarray) -> np.ndarray:
        """Inverte a diferenciação."""
        resultado = serie_diff.copy()
        
        for i in range(self.d - 1, -1, -1):
            resultado = np.concatenate([[valores_iniciais[i]], resultado])
            resultado = np.cumsum(resultado)
        
        return resultado
    
    def _log_verossimilhanca(self, params: np.ndarray, y: np.ndarray) -> float:
        """
        Calcula log-verossimilhança negativa (para minimização).
        
        Args:
            params: [c, φ₁,...,φ_p, θ₁,...,θ_q, σ²]
            y: Série diferenciada
        """
        n = len(y)
        
        # Extrair parâmetros
        c = params[0]
        ar = params[1:1+self.p] if self.p > 0 else np.array([])
        ma = params[1+self.p:1+self.p+self.q] if self.q > 0 else np.array([])
        sigma2 = params[-1]
        
        if sigma2 <= 0:
            return 1e10
        
        # Calcular resíduos
        residuos = np.zeros(n)
        max_lag = max(self.p, self.q)
        
        for t in range(max_lag, n):
            # Componente AR
            ar_term = 0.0
            for i in range(self.p):
                if t - i - 1 >= 0:
                    ar_term += ar[i] * y[t - i - 1]
            
            # Componente MA
            ma_term = 0.0
            for j in range(self.q):
                if t - j - 1 >= 0:
                    ma_term += ma[j] * residuos[t - j - 1]
            
            residuos[t] = y[t] - c - ar_term - ma_term
        
        # Log-verossimilhança Gaussiana
        residuos_validos = residuos[max_lag:]
        n_validos = len(residuos_validos)
        
        if n_validos == 0:
            return 1e10
        
        ll = -0.5 * n_validos * np.log(2 * np.pi * sigma2)
        ll -= 0.5 * np.sum(residuos_validos**2) / sigma2
        
        return -ll  # Negativo para minimização
    
    def ajustar(self, serie: np.ndarray) -> ResultadoARIMA:
        """
        Ajusta modelo ARIMA aos dados.
        
        Args:
            serie: Série temporal original
            
        Returns:
            ResultadoARIMA
        """
        self.serie_original = serie
        self.serie_diferenciada = self.diferenciar(serie)
        
        y = self.serie_diferenciada
        n = len(y)
        
        # Parâmetros iniciais
        n_params = 1 + self.p + self.q + 1  # c + AR + MA + σ²
        params_iniciais = np.zeros(n_params)
        params_iniciais[0] = np.mean(y)  # c
        params_iniciais[-1] = np.var(y)  # σ²
        
        # Limites
        bounds = [(None, None)]  # c
        bounds += [(-0.99, 0.99)] * self.p  # AR (estacionariedade)
        bounds += [(-0.99, 0.99)] * self.q  # MA (invertibilidade)
        bounds += [(1e-10, None)]  # σ²
        
        # Otimizar
        resultado_opt = minimize(
            self._log_verossimilhanca,
            params_iniciais,
            args=(y,),
            method='L-BFGS-B',
            bounds=bounds
        )
        
        params = resultado_opt.x
        
        self.constante = params[0]
        self.coef_ar = params[1:1+self.p] if self.p > 0 else np.array([])
        self.coef_ma = params[1+self.p:1+self.p+self.q] if self.q > 0 else np.array([])
        self.sigma2 = params[-1]
        
        # Calcular resíduos e valores ajustados
        residuos = np.zeros(n)
        ajustados = np.zeros(n)
        max_lag = max(self.p, self.q)
        
        for t in range(max_lag, n):
            ar_term = sum(self.coef_ar[i] * y[t-i-1] for i in range(self.p) if t-i-1 >= 0)
            ma_term = sum(self.coef_ma[j] * residuos[t-j-1] for j in range(self.q) if t-j-1 >= 0)
            
            ajustados[t] = self.constante + ar_term + ma_term
            residuos[t] = y[t] - ajustados[t]
        
        # Critérios de informação
        ll = -resultado_opt.fun
        k = n_params
        aic = 2 * k - 2 * ll
        bic = k * np.log(n) - 2 * ll
        
        self.resultado = ResultadoARIMA(
            ordem=(self.p, self.d, self.q),
            coef_ar=self.coef_ar,
            coef_ma=self.coef_ma,
            constante=self.constante,
            sigma2=self.sigma2,
            log_verossimilhanca=ll,
            aic=aic,
            bic=bic,
            residuos=residuos,
            valores_ajustados=ajustados
        )
        
        return self.resultado
    
    def prever(self, passos: int, nivel_confianca: float = 0.95) -> PrevisaoARIMA:
        """
        Faz previsão para h passos à frente.
        
        Args:
            passos: Número de passos à frente
            nivel_confianca: Nível de confiança para intervalos
            
        Returns:
            PrevisaoARIMA
        """
        if self.resultado is None:
            raise ValueError("Modelo não ajustado. Chame ajustar() primeiro.")
        
        y = self.serie_diferenciada
        n = len(y)
        
        # Previsão na série diferenciada
        previsoes = np.zeros(passos)
        residuos_ext = np.concatenate([self.resultado.residuos, np.zeros(passos)])
        y_ext = np.concatenate([y, np.zeros(passos)])
        
        for h in range(passos):
            t = n + h
            
            ar_term = 0.0
            for i in range(self.p):
                if t - i - 1 < n:
                    ar_term += self.coef_ar[i] * y[t - i - 1]
                else:
                    ar_term += self.coef_ar[i] * previsoes[t - i - 1 - n]
            
            ma_term = 0.0
            for j in range(self.q):
                if t - j - 1 < n:
                    ma_term += self.coef_ma[j] * residuos_ext[t - j - 1]
                # Para h > q, resíduos futuros são zero
            
            previsoes[h] = self.constante + ar_term + ma_term
            y_ext[t] = previsoes[h]
        
        # Integrar de volta à escala original
        if self.d > 0:
            ultimos_valores = self.serie_original[-self.d:]
            previsao_integrada = self.integrar(
                np.concatenate([self.serie_diferenciada, previsoes]),
                ultimos_valores
            )[-passos:]
        else:
            previsao_integrada = previsoes
        
        # Intervalos de confiança
        z = norm.ppf((1 + nivel_confianca) / 2)
        
        # Variância da previsão cresce com horizonte
        # Para simplificar, usamos aproximação
        var_previsao = np.arange(1, passos + 1) * self.sigma2
        std_previsao = np.sqrt(var_previsao)
        
        if self.d > 0:
            # Ajustar para integração
            std_previsao = std_previsao * np.sqrt(np.arange(1, passos + 1))
        
        return PrevisaoARIMA(
            passos=passos,
            previsao=previsao_integrada,
            intervalo_inferior=previsao_integrada - z * std_previsao,
            intervalo_superior=previsao_integrada + z * std_previsao,
            nivel_confianca=nivel_confianca
        )


class SeletorOrdemARIMA:
    """Seleciona automaticamente a melhor ordem ARIMA via AIC/BIC."""
    
    def __init__(self, p_max: int = 5, d_max: int = 2, q_max: int = 5):
        """
        Args:
            p_max: Ordem AR máxima
            d_max: Diferenciação máxima
            q_max: Ordem MA máxima
        """
        self.p_max = p_max
        self.d_max = d_max
        self.q_max = q_max
    
    def selecionar(self, serie: np.ndarray, criterio: str = 'aic') -> Tuple[int, int, int]:
        """
        Seleciona melhor ordem testando todas combinações.
        
        Args:
            serie: Série temporal
            criterio: 'aic' ou 'bic'
            
        Returns:
            (p, d, q) ótimos
        """
        melhor_criterio = float('inf')
        melhor_ordem = (1, 1, 1)
        
        for p in range(self.p_max + 1):
            for d in range(self.d_max + 1):
                for q in range(self.q_max + 1):
                    if p == 0 and q == 0:
                        continue
                    
                    try:
                        modelo = ModeloARIMA(p, d, q)
                        resultado = modelo.ajustar(serie)
                        
                        valor = resultado.aic if criterio == 'aic' else resultado.bic
                        
                        if valor < melhor_criterio:
                            melhor_criterio = valor
                            melhor_ordem = (p, d, q)
                    
                    except Exception:
                        continue
        
        return melhor_ordem
    
    def ajustar_melhor(self, serie: np.ndarray, criterio: str = 'aic') -> ResultadoARIMA:
        """
        Ajusta modelo com melhor ordem.
        
        Args:
            serie: Série temporal
            criterio: Critério de seleção
            
        Returns:
            ResultadoARIMA do melhor modelo
        """
        p, d, q = self.selecionar(serie, criterio)
        modelo = ModeloARIMA(p, d, q)
        return modelo.ajustar(serie)


class TesteEstacionariedade:
    """Testes de estacionariedade para séries temporais."""
    
    @staticmethod
    def adf_simplificado(serie: np.ndarray, lags: int = None) -> dict:
        """
        Teste ADF (Augmented Dickey-Fuller) simplificado.
        
        H0: Série tem raiz unitária (não estacionária)
        H1: Série é estacionária
        
        Args:
            serie: Série temporal
            lags: Número de lags (se None, usa regra de Schwert)
            
        Returns:
            Dicionário com estatística e conclusão
        """
        n = len(serie)
        
        if lags is None:
            lags = int(np.floor(12 * (n / 100) ** 0.25))
            lags = min(lags, n // 4)
        
        # Primeira diferença
        dy = np.diff(serie)
        
        # Regressão: Δy_t = α + β*y_{t-1} + Σγ_j*Δy_{t-j} + ε_t
        # Simplificação: apenas y_{t-1}
        y_lag = serie[:-1]
        
        # Regressão linear simples
        X = np.column_stack([np.ones(len(dy)), y_lag])
        
        try:
            beta = np.linalg.lstsq(X, dy, rcond=None)[0]
            residuos = dy - X @ beta
            
            # Estatística t
            se = np.std(residuos) / np.std(y_lag)
            t_stat = beta[1] / se
            
            # Valores críticos aproximados (MacKinnon)
            cv_1pct = -3.43
            cv_5pct = -2.86
            cv_10pct = -2.57
            
            estacionaria = t_stat < cv_5pct
            
            return {
                'estatistica_t': float(t_stat),
                'valor_critico_1pct': cv_1pct,
                'valor_critico_5pct': cv_5pct,
                'valor_critico_10pct': cv_10pct,
                'estacionaria_5pct': estacionaria,
                'lags_usados': lags
            }
        
        except Exception as e:
            return {
                'erro': str(e),
                'estacionaria_5pct': False
            }
    
    @staticmethod
    def kpss_simplificado(serie: np.ndarray) -> dict:
        """
        Teste KPSS simplificado.
        
        H0: Série é estacionária
        H1: Série tem raiz unitária
        
        (Oposto ao ADF)
        """
        n = len(serie)
        
        # Remover média
        y_centrado = serie - np.mean(serie)
        
        # Soma cumulativa dos resíduos
        S = np.cumsum(y_centrado)
        
        # Estatística KPSS
        estatistica = np.sum(S**2) / (n**2 * np.var(serie))
        
        # Valores críticos aproximados (nível)
        cv_10pct = 0.347
        cv_5pct = 0.463
        cv_1pct = 0.739
        
        estacionaria = estatistica < cv_5pct
        
        return {
            'estatistica': float(estatistica),
            'valor_critico_1pct': cv_1pct,
            'valor_critico_5pct': cv_5pct,
            'valor_critico_10pct': cv_10pct,
            'estacionaria_5pct': estacionaria
        }
