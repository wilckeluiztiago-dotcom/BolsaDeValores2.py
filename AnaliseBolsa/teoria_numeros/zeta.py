"""
Módulo de Função Zeta de Riemann
Autor: Luiz Tiago Wilcke
Data: 2025-12-07

Implementa:
- Função zeta ζ(s) para s > 1
- Análise de distribuição de primos
- Aplicações em volatilidade de mercado
"""

import numpy as np
from typing import Tuple
import math


class FuncaoZeta:
    """
    Função Zeta de Riemann: ζ(s) = Σ(n=1 to ∞) 1/n^s
    
    Para s > 1, a série converge.
    
    Aplicação financeira: A distribuição de primos tem analogias
    com a distribuição de eventos raros (crashes, rallies).
    """
    
    def __init__(self, precisao: int = 1000):
        """
        Args:
            precisao: Número de termos para aproximação
        """
        self.precisao = precisao
    
    def zeta(self, s: float) -> float:
        """
        Calcula ζ(s) para s real > 1.
        
        Args:
            s: Argumento real > 1
            
        Returns:
            Valor aproximado de ζ(s)
        """
        if s <= 1:
            raise ValueError("ζ(s) diverge para s ≤ 1")
        
        # Soma direta com correção de Euler-Maclaurin
        soma = sum(1.0 / (n ** s) for n in range(1, self.precisao + 1))
        
        # Correção para convergência mais rápida
        correcao = 1.0 / ((s - 1) * (self.precisao ** (s - 1)))
        
        return soma + correcao
    
    def zeta_valores_especiais(self) -> dict:
        """
        Retorna valores especiais conhecidos de ζ(s).
        
        ζ(2) = π²/6 ≈ 1.6449...
        ζ(3) ≈ 1.2021... (Constante de Apéry)
        ζ(4) = π⁴/90 ≈ 1.0823...
        """
        return {
            2: np.pi**2 / 6,
            3: 1.2020569031595943,  # Constante de Apéry
            4: np.pi**4 / 90,
            6: np.pi**6 / 945,
            8: np.pi**8 / 9450
        }
    
    def funcao_eta_dirichlet(self, s: float) -> float:
        """
        Função Eta de Dirichlet: η(s) = (1 - 2^(1-s)) * ζ(s)
        
        η(s) = Σ(n=1 to ∞) (-1)^(n-1) / n^s
        
        Converge para s > 0.
        """
        if s <= 0:
            raise ValueError("η(s) diverge para s ≤ 0")
        
        soma = sum(((-1)**(n-1)) / (n ** s) for n in range(1, self.precisao + 1))
        return soma
    
    def produto_euler(self, s: float, n_primos: int = 100) -> float:
        """
        Fórmula do Produto de Euler:
        
        ζ(s) = Π(p primo) 1/(1 - p^(-s))
        
        Demonstra a conexão entre ζ(s) e primos.
        
        Args:
            s: Argumento real > 1
            n_primos: Quantidade de primos a usar
        """
        from .primos import CrivoEratostenes
        
        crivo = CrivoEratostenes(n_primos * 20)
        primos = crivo.obter_primos()[:n_primos]
        
        produto = 1.0
        for p in primos:
            produto *= 1.0 / (1.0 - p ** (-s))
        
        return produto


class DistribuicaoPrimos:
    """
    Análise da distribuição de primos usando teoria analítica.
    
    Teorema dos Números Primos: π(x) ~ x / ln(x)
    """
    
    @staticmethod
    def li_logaritmica(x: float) -> float:
        """
        Integral Logarítmica: li(x) = ∫(2 to x) dt/ln(t)
        
        Melhor aproximação para π(x) do que x/ln(x).
        """
        if x <= 2:
            return 0.0
        
        # Aproximação numérica usando soma de Riemann
        n_pontos = 10000
        t = np.linspace(2.0001, x, n_pontos)
        dt = (x - 2) / n_pontos
        
        return float(np.sum(1.0 / np.log(t)) * dt)
    
    @staticmethod
    def densidade_primos(x: float) -> float:
        """
        Densidade de primos em torno de x.
        
        d(x) ≈ 1 / ln(x)
        
        Para x grande, ~1/ln(x) dos números são primos.
        """
        if x <= 1:
            return 0.0
        return 1.0 / np.log(x)
    
    @staticmethod
    def gap_medio(x: float) -> float:
        """
        Gap médio entre primos consecutivos próximos a x.
        
        gap ≈ ln(x)
        """
        if x <= 2:
            return 1.0
        return np.log(x)


class AnalisadorVolatilidadeZeta:
    """
    Usa propriedades da função zeta para analisar volatilidade.
    
    Hipótese: Eventos extremos de mercado seguem distribuição
    similar à dos primos (esparsos mas inevitáveis).
    """
    
    def __init__(self, retornos: np.ndarray):
        """
        Args:
            retornos: Série de retornos do ativo
        """
        self.retornos = retornos
        self.zeta = FuncaoZeta()
    
    def calcular_expoente_cauda(self) -> float:
        """
        Estima expoente α da distribuição de cauda pesada.
        
        Se P(|r| > x) ~ x^(-α), então retornos extremos
        seguem lei de potência.
        
        Relacionado a ζ(α) = Σ n^(-α)
        """
        retornos_abs = np.abs(self.retornos)
        retornos_extremos = retornos_abs[retornos_abs > np.percentile(retornos_abs, 90)]
        
        if len(retornos_extremos) < 10:
            return 3.0  # Valor default (caudas mais leves que Normal)
        
        # Estimador de Hill
        retornos_ordenados = np.sort(retornos_extremos)[::-1]
        n = len(retornos_ordenados)
        k = max(int(n * 0.1), 5)  # Top 10%
        
        log_soma = sum(np.log(retornos_ordenados[i] / retornos_ordenados[k]) 
                       for i in range(k))
        
        if log_soma > 0:
            alpha = k / log_soma
        else:
            alpha = 3.0
        
        return alpha
    
    def probabilidade_evento_extremo(self, limiar: float) -> float:
        """
        Estima probabilidade de evento extremo usando lei de potência.
        
        P(|r| > limiar) ≈ (σ/limiar)^α
        
        Args:
            limiar: Limiar de retorno extremo
        """
        alpha = self.calcular_expoente_cauda()
        sigma = np.std(self.retornos)
        
        if limiar <= 0:
            return 1.0
        
        prob = (sigma / limiar) ** alpha
        return min(prob, 1.0)
    
    def tempo_esperado_extremo(self, limiar: float) -> float:
        """
        Tempo médio esperado até evento extremo.
        
        Análogo ao gap médio entre primos.
        
        Args:
            limiar: Limiar de retorno extremo
            
        Returns:
            Número esperado de dias até evento
        """
        prob = self.probabilidade_evento_extremo(limiar)
        
        if prob <= 0:
            return float('inf')
        
        return 1.0 / prob


class FuncoesMultiplicativas:
    """
    Funções multiplicativas da teoria dos números.
    
    f é multiplicativa se f(mn) = f(m)f(n) para gcd(m,n) = 1
    """
    
    @staticmethod
    def funcao_divisor(n: int, k: int = 0) -> int:
        """
        Função divisor σk(n) = Σ(d|n) d^k
        
        σ0(n) = número de divisores
        σ1(n) = soma dos divisores
        
        Args:
            n: Número inteiro positivo
            k: Expoente
        """
        if n <= 0:
            return 0
        
        soma = 0
        for d in range(1, int(n**0.5) + 1):
            if n % d == 0:
                soma += d ** k
                if d != n // d:
                    soma += (n // d) ** k
        
        return soma
    
    @staticmethod
    def funcao_liouville(n: int) -> int:
        """
        Função de Liouville: λ(n) = (-1)^Ω(n)
        
        onde Ω(n) = número total de fatores primos de n (com repetição)
        """
        if n <= 0:
            return 0
        
        omega = 0
        temp = n
        d = 2
        
        while d * d <= temp:
            while temp % d == 0:
                omega += 1
                temp //= d
            d += 1
        
        if temp > 1:
            omega += 1
        
        return (-1) ** omega
    
    @staticmethod
    def funcao_carmichael(n: int) -> int:
        """
        Função de Carmichael λ(n): menor m tal que a^m ≡ 1 (mod n)
        para todo a coprimo com n.
        
        Relacionada ao período de ciclos.
        """
        if n <= 0:
            return 0
        if n == 1:
            return 1
        
        from .primos import FatoracaoInteiros
        
        fatoracao = FatoracaoInteiros()
        fatores = fatoracao.fatorar(n)
        
        def lambda_primo_potencia(p: int, k: int) -> int:
            if p == 2:
                if k == 1:
                    return 1
                elif k == 2:
                    return 2
                else:
                    return 2 ** (k - 2)
            else:
                return (p - 1) * (p ** (k - 1))
        
        lambdas = [lambda_primo_potencia(p, k) for p, k in fatores]
        
        # MDC de todos os lambdas
        from math import gcd
        from functools import reduce
        
        def lcm(a, b):
            return a * b // gcd(a, b)
        
        return reduce(lcm, lambdas)
