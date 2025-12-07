"""
Módulo de Sequências Numéricas
Autor: Luiz Tiago Wilcke
Data: 2025-12-07

Implementa:
- Fibonacci e Extensões (níveis de retração)
- Sequência de Lucas
- Números Harmônicos
- Aplicações em suporte/resistência
"""

import numpy as np
from typing import List, Tuple, Generator
from functools import lru_cache


class SequenciaFibonacci:
    """
    Sequência de Fibonacci e aplicações em análise técnica.
    
    Níveis de Fibonacci são usados para identificar:
    - Suportes e resistências
    - Zonas de retração após movimentos
    - Extensões de preço
    """
    
    # Razões de Fibonacci clássicas
    RATIOS_RETRACAO = [0.236, 0.382, 0.500, 0.618, 0.786]
    RATIOS_EXTENSAO = [1.000, 1.272, 1.414, 1.618, 2.000, 2.618]
    
    def __init__(self, n_termos: int = 50):
        """
        Args:
            n_termos: Quantidade de termos a gerar
        """
        self.n_termos = n_termos
        self.sequencia = self._gerar_sequencia()
    
    def _gerar_sequencia(self) -> List[int]:
        """Gera sequência de Fibonacci."""
        fib = [0, 1]
        for i in range(2, self.n_termos):
            fib.append(fib[i-1] + fib[i-2])
        return fib
    
    @staticmethod
    @lru_cache(maxsize=1000)
    def fibonacci(n: int) -> int:
        """
        Retorna n-ésimo termo de Fibonacci (com memoização).
        
        F(0) = 0, F(1) = 1, F(n) = F(n-1) + F(n-2)
        """
        if n <= 0:
            return 0
        if n == 1:
            return 1
        return SequenciaFibonacci.fibonacci(n-1) + SequenciaFibonacci.fibonacci(n-2)
    
    @staticmethod
    def formula_binet(n: int) -> float:
        """
        Fórmula fechada de Binet para Fibonacci.
        
        F(n) = (φ^n - ψ^n) / √5
        onde φ = (1+√5)/2, ψ = (1-√5)/2
        """
        phi = (1 + np.sqrt(5)) / 2  # Razão áurea
        psi = (1 - np.sqrt(5)) / 2
        return round((phi**n - psi**n) / np.sqrt(5))
    
    def calcular_retracao(self, preco_alto: float, preco_baixo: float) -> dict:
        """
        Calcula níveis de retração de Fibonacci.
        
        Usado para identificar onde o preço pode encontrar suporte
        após uma queda, ou resistência após uma alta.
        
        Args:
            preco_alto: Preço máximo do movimento
            preco_baixo: Preço mínimo do movimento
            
        Returns:
            Dicionário com níveis de retração
        """
        diferenca = preco_alto - preco_baixo
        
        niveis = {}
        for ratio in self.RATIOS_RETRACAO:
            nivel = preco_alto - (diferenca * ratio)
            niveis[f"{ratio*100:.1f}%"] = round(nivel, 2)
        
        niveis["0.0%"] = preco_alto
        niveis["100.0%"] = preco_baixo
        
        return niveis
    
    def calcular_extensao(self, preco_alto: float, preco_baixo: float, 
                          preco_retorno: float) -> dict:
        """
        Calcula níveis de extensão de Fibonacci.
        
        Usado para projetar até onde um movimento pode ir
        após uma retração.
        
        Args:
            preco_alto: Preço máximo inicial
            preco_baixo: Preço mínimo (retração)
            preco_retorno: Preço de retorno após retração
            
        Returns:
            Dicionário com níveis de extensão
        """
        diferenca = preco_alto - preco_baixo
        
        niveis = {}
        for ratio in self.RATIOS_EXTENSAO:
            nivel = preco_retorno + (diferenca * ratio)
            niveis[f"{ratio*100:.1f}%"] = round(nivel, 2)
        
        return niveis
    
    def identificar_niveis_proximos(self, preco_atual: float, 
                                     niveis: dict, 
                                     tolerancia: float = 0.02) -> List[str]:
        """
        Identifica níveis de Fibonacci próximos ao preço atual.
        
        Args:
            preco_atual: Preço atual do ativo
            niveis: Dicionário de níveis calculados
            tolerancia: Tolerância percentual
            
        Returns:
            Lista de níveis próximos
        """
        proximos = []
        
        for nome, valor in niveis.items():
            diferenca_relativa = abs(preco_atual - valor) / valor
            if diferenca_relativa <= tolerancia:
                proximos.append(f"{nome}: R${valor:.2f}")
        
        return proximos


class SequenciaLucas:
    """
    Sequência de Lucas - relacionada a Fibonacci.
    
    L(0) = 2, L(1) = 1, L(n) = L(n-1) + L(n-2)
    
    Propriedade: L(n) = F(n-1) + F(n+1)
    """
    
    def __init__(self, n_termos: int = 50):
        self.n_termos = n_termos
        self.sequencia = self._gerar_sequencia()
    
    def _gerar_sequencia(self) -> List[int]:
        """Gera sequência de Lucas."""
        lucas = [2, 1]
        for i in range(2, self.n_termos):
            lucas.append(lucas[i-1] + lucas[i-2])
        return lucas
    
    @staticmethod
    @lru_cache(maxsize=1000)
    def lucas(n: int) -> int:
        """Retorna n-ésimo termo de Lucas."""
        if n == 0:
            return 2
        if n == 1:
            return 1
        return SequenciaLucas.lucas(n-1) + SequenciaLucas.lucas(n-2)
    
    def relacao_fibonacci(self, n: int) -> bool:
        """
        Verifica relação: L(n) * F(n) = F(2n)
        """
        lucas_n = self.lucas(n)
        fib_n = SequenciaFibonacci.fibonacci(n)
        fib_2n = SequenciaFibonacci.fibonacci(2*n)
        
        return lucas_n * fib_n == fib_2n


class NumerosHarmonicos:
    """
    Números Harmônicos: H(n) = 1 + 1/2 + 1/3 + ... + 1/n
    
    Aplicados em análise de convergência de séries de preços.
    """
    
    @staticmethod
    def harmonico(n: int) -> float:
        """
        Calcula H(n).
        
        Para n grande, H(n) ≈ ln(n) + γ (constante de Euler-Mascheroni)
        """
        if n <= 0:
            return 0.0
        return sum(1.0/k for k in range(1, n+1))
    
    @staticmethod
    def gamma_euler_mascheroni() -> float:
        """
        Constante de Euler-Mascheroni: γ ≈ 0.5772156649...
        
        γ = lim(n→∞) [H(n) - ln(n)]
        """
        return 0.5772156649015329
    
    @staticmethod
    def harmonico_generalizado(n: int, s: float) -> float:
        """
        Número harmônico generalizado: H(n,s) = Σ(k=1 to n) 1/k^s
        
        Args:
            n: Limite superior
            s: Expoente
        """
        if n <= 0:
            return 0.0
        return sum(1.0/(k**s) for k in range(1, n+1))


class RazaoAurea:
    """
    Razão Áurea φ = (1+√5)/2 ≈ 1.618...
    
    Propriedades únicas em análise técnica.
    """
    
    PHI = (1 + np.sqrt(5)) / 2  # ≈ 1.6180339887
    PSI = (1 - np.sqrt(5)) / 2  # ≈ -0.6180339887
    
    @classmethod
    def potencia(cls, n: int) -> float:
        """φ^n = F(n)*φ + F(n-1)"""
        return cls.PHI ** n
    
    @classmethod
    def espiral_aurea(cls, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Coordenadas da espiral áurea.
        
        r = a * φ^(2θ/π)
        
        Args:
            theta: Array de ângulos
            
        Returns:
            (x, y) coordenadas
        """
        a = 1.0
        r = a * cls.PHI ** (2 * theta / np.pi)
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        return x, y
    
    @classmethod
    def projecao_preco(cls, preco_base: float, direcao: str = 'alta') -> List[float]:
        """
        Projeta preços usando razão áurea.
        
        Args:
            preco_base: Preço de referência
            direcao: 'alta' ou 'baixa'
            
        Returns:
            Lista de níveis projetados
        """
        niveis = []
        
        if direcao == 'alta':
            for i in range(1, 6):
                niveis.append(preco_base * (cls.PHI ** (i * 0.5)))
        else:
            for i in range(1, 6):
                niveis.append(preco_base / (cls.PHI ** (i * 0.5)))
        
        return niveis


class SequenciasTribonacci:
    """
    Sequência de Tribonacci (extensão de Fibonacci).
    
    T(0) = 0, T(1) = 0, T(2) = 1
    T(n) = T(n-1) + T(n-2) + T(n-3)
    """
    
    @staticmethod
    @lru_cache(maxsize=1000)
    def tribonacci(n: int) -> int:
        """Retorna n-ésimo termo de Tribonacci."""
        if n <= 1:
            return 0
        if n == 2:
            return 1
        return (SequenciasTribonacci.tribonacci(n-1) + 
                SequenciasTribonacci.tribonacci(n-2) + 
                SequenciasTribonacci.tribonacci(n-3))
    
    @staticmethod
    def constante_tribonacci() -> float:
        """
        Constante de Tribonacci ≈ 1.8393...
        
        Raiz real de x³ = x² + x + 1
        """
        return 1.8392867552141612


class AnalisadorNiveisFibonacci:
    """
    Analisa série de preços usando níveis de Fibonacci
    para identificar suportes, resistências e zonas de reversão.
    """
    
    def __init__(self, precos: np.ndarray):
        """
        Args:
            precos: Array de preços de fechamento
        """
        self.precos = precos
        self.fib = SequenciaFibonacci()
    
    def detectar_swing_points(self, janela: int = 5) -> Tuple[List[int], List[int]]:
        """
        Detecta pontos de máximo e mínimo locais.
        
        Args:
            janela: Tamanho da janela para detecção
            
        Returns:
            (índices_maximos, índices_minimos)
        """
        maximos = []
        minimos = []
        
        for i in range(janela, len(self.precos) - janela):
            janela_esq = self.precos[i-janela:i]
            janela_dir = self.precos[i+1:i+janela+1]
            preco_atual = self.precos[i]
            
            # Máximo local
            if preco_atual > max(janela_esq) and preco_atual > max(janela_dir):
                maximos.append(i)
            
            # Mínimo local
            if preco_atual < min(janela_esq) and preco_atual < min(janela_dir):
                minimos.append(i)
        
        return maximos, minimos
    
    def calcular_todos_niveis(self, janela: int = 20) -> dict:
        """
        Calcula níveis de Fibonacci para todos os swings recentes.
        
        Args:
            janela: Período para busca de swings
            
        Returns:
            Dicionário com níveis calculados
        """
        inicio = max(0, len(self.precos) - janela)
        precos_recentes = self.precos[inicio:]
        
        preco_alto = float(np.max(precos_recentes))
        preco_baixo = float(np.min(precos_recentes))
        
        return {
            'retracao': self.fib.calcular_retracao(preco_alto, preco_baixo),
            'extensao': self.fib.calcular_extensao(
                preco_alto, preco_baixo, preco_alto * 0.9
            ),
            'preco_alto': preco_alto,
            'preco_baixo': preco_baixo,
            'amplitude': preco_alto - preco_baixo
        }
    
    def gerar_sinal(self, preco_atual: float) -> dict:
        """
        Gera sinal baseado em proximidade a níveis de Fibonacci.
        
        Args:
            preco_atual: Preço atual do ativo
            
        Returns:
            Sinal de trading
        """
        niveis = self.calcular_todos_niveis()
        
        # Verificar proximidade a níveis
        retracao = niveis['retracao']
        
        sinal = {
            'preco_atual': preco_atual,
            'nivel_mais_proximo': None,
            'distancia': float('inf'),
            'tipo_sinal': 'neutro'
        }
        
        for nome, valor in retracao.items():
            distancia = abs(preco_atual - valor)
            if distancia < sinal['distancia']:
                sinal['distancia'] = distancia
                sinal['nivel_mais_proximo'] = (nome, valor)
        
        # Determinar tipo de sinal
        if sinal['distancia'] / preco_atual < 0.01:  # Dentro de 1%
            ratio = float(sinal['nivel_mais_proximo'][0].replace('%', '')) / 100
            if ratio >= 0.618:
                sinal['tipo_sinal'] = 'compra_forte'
            elif ratio >= 0.5:
                sinal['tipo_sinal'] = 'compra'
            elif ratio <= 0.236:
                sinal['tipo_sinal'] = 'venda'
        
        return sinal
