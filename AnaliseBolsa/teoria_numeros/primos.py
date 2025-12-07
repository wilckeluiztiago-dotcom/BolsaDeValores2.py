"""
Módulo de Números Primos
Autor: Luiz Tiago Wilcke
Data: 2025-12-07

Implementa:
- Crivo de Eratóstenes otimizado
- Teste de primalidade Miller-Rabin
- Função π(x) - contagem de primos
- Aplicações em análise de ciclos de mercado
"""

import numpy as np
from typing import List, Tuple
import math


class CrivoEratostenes:
    """Crivo de Eratóstenes otimizado."""
    
    def __init__(self, limite: int):
        """
        Args:
            limite: Limite superior para busca de primos
        """
        self.limite = limite
        self.primos: List[int] = []
        self.eh_primo: np.ndarray = None
        self._gerar()
    
    def _gerar(self):
        """Gera lista de primos usando crivo segmentado."""
        # Crivo simples para números pequenos
        n = self.limite
        self.eh_primo = np.ones(n + 1, dtype=bool)
        self.eh_primo[0] = self.eh_primo[1] = False
        
        for i in range(2, int(n**0.5) + 1):
            if self.eh_primo[i]:
                self.eh_primo[i*i::i] = False
        
        self.primos = list(np.where(self.eh_primo)[0])
    
    def obter_primos(self) -> List[int]:
        """Retorna lista de primos."""
        return self.primos
    
    def obter_primos_ate(self, n: int) -> List[int]:
        """Retorna primos até n."""
        return [p for p in self.primos if p <= n]
    
    def contar_primos_ate(self, n: int) -> int:
        """
        Função π(x) - conta primos até n.
        
        Args:
            n: Limite superior
            
        Returns:
            Quantidade de primos <= n
        """
        return sum(1 for p in self.primos if p <= n)


class TestePrimalidade:
    """Testes de primalidade diversos."""
    
    @staticmethod
    def miller_rabin(n: int, k: int = 40) -> bool:
        """
        Teste de primalidade Miller-Rabin probabilístico.
        
        Args:
            n: Número a testar
            k: Número de testemunhas (mais = mais preciso)
            
        Returns:
            True se provavelmente primo
        """
        if n < 2:
            return False
        if n == 2 or n == 3:
            return True
        if n % 2 == 0:
            return False
        
        # Escrever n-1 como 2^r * d
        r, d = 0, n - 1
        while d % 2 == 0:
            r += 1
            d //= 2
        
        # Testemunhas
        def verificar(a: int) -> bool:
            x = pow(a, d, n)
            if x == 1 or x == n - 1:
                return True
            for _ in range(r - 1):
                x = pow(x, 2, n)
                if x == n - 1:
                    return True
            return False
        
        # Testemunhas determinísticas para n < 3,317,044,064,679,887,385,961,981
        if n < 2047:
            testemunhas = [2]
        elif n < 1373653:
            testemunhas = [2, 3]
        elif n < 9080191:
            testemunhas = [31, 73]
        elif n < 25326001:
            testemunhas = [2, 3, 5]
        elif n < 3215031751:
            testemunhas = [2, 3, 5, 7]
        else:
            testemunhas = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
        
        return all(verificar(a) for a in testemunhas if a < n)
    
    @staticmethod
    def fermat(n: int, k: int = 10) -> bool:
        """
        Teste de Fermat (menos confiável que Miller-Rabin).
        
        Args:
            n: Número a testar
            k: Número de iterações
            
        Returns:
            True se provavelmente primo
        """
        if n < 2:
            return False
        if n == 2:
            return True
        if n % 2 == 0:
            return False
        
        for _ in range(k):
            a = np.random.randint(2, n)
            if pow(a, n - 1, n) != 1:
                return False
        return True


class AnalisadorCiclosPrimos:
    """
    Usa propriedades de primos para detectar ciclos em séries financeiras.
    
    Teoria: Ciclos de mercado podem ter comprimentos relacionados
    a números primos (padrões que resistem a decomposição).
    """
    
    def __init__(self, serie: np.ndarray):
        """
        Args:
            serie: Série temporal a analisar
        """
        self.serie = serie
        self.n = len(serie)
        self.crivo = CrivoEratostenes(self.n)
    
    def detectar_ciclos_primos(self, tolerancia: float = 0.1) -> List[Tuple[int, float]]:
        """
        Detecta ciclos com comprimentos primos.
        
        Args:
            tolerancia: Limiar de correlação
            
        Returns:
            Lista de (período, correlação)
        """
        ciclos_detectados = []
        
        for p in self.crivo.obter_primos_ate(self.n // 2):
            if p < 5:
                continue
            
            # Calcular autocorrelação no lag p
            if p < self.n:
                serie_shifted = self.serie[p:]
                serie_original = self.serie[:len(serie_shifted)]
                
                if len(serie_original) > 0:
                    correlacao = np.corrcoef(serie_original, serie_shifted)[0, 1]
                    
                    if abs(correlacao) > tolerancia:
                        ciclos_detectados.append((p, correlacao))
        
        return sorted(ciclos_detectados, key=lambda x: abs(x[1]), reverse=True)
    
    def analisar_gaps_primos(self) -> dict:
        """
        Analisa gaps entre primos consecutivos.
        
        Gaps grandes podem indicar períodos estáveis.
        
        Returns:
            Estatísticas sobre gaps de primos
        """
        primos = self.crivo.obter_primos_ate(self.n)
        gaps = np.diff(primos)
        
        return {
            'gaps': gaps.tolist(),
            'media_gap': float(np.mean(gaps)),
            'max_gap': int(np.max(gaps)),
            'desvio_padrao': float(np.std(gaps)),
            'assimetria': float(np.mean(((gaps - np.mean(gaps)) / np.std(gaps)) ** 3))
        }


class FatoracaoInteiros:
    """Fatoração em primos."""
    
    def __init__(self):
        self.crivo = CrivoEratostenes(10000)
    
    def fatorar(self, n: int) -> List[Tuple[int, int]]:
        """
        Fatora n em primos.
        
        Args:
            n: Número a fatorar
            
        Returns:
            Lista de (primo, expoente)
        """
        if n <= 1:
            return []
        
        fatores = []
        
        for p in self.crivo.obter_primos():
            if p * p > n:
                break
            
            exp = 0
            while n % p == 0:
                n //= p
                exp += 1
            
            if exp > 0:
                fatores.append((p, exp))
        
        if n > 1:
            fatores.append((n, 1))
        
        return fatores
    
    def phi_euler(self, n: int) -> int:
        """
        Função φ de Euler.
        
        Args:
            n: Número inteiro positivo
            
        Returns:
            φ(n) = quantidade de inteiros <= n coprimos com n
        """
        resultado = n
        fatores = self.fatorar(n)
        
        for p, _ in fatores:
            resultado = resultado * (p - 1) // p
        
        return resultado
    
    def funcao_mobius(self, n: int) -> int:
        """
        Função de Möbius μ(n).
        
        Returns:
            0 se n tem fator quadrado
            (-1)^k se n = p1*p2*...*pk (k primos distintos)
        """
        fatores = self.fatorar(n)
        
        for _, exp in fatores:
            if exp > 1:
                return 0
        
        return (-1) ** len(fatores)


def pi_primos(x: float) -> int:
    """
    Função π(x) - conta primos até x.
    
    Para x grande, usa aproximação li(x).
    
    Args:
        x: Limite superior
        
    Returns:
        Aproximação de π(x)
    """
    if x < 2:
        return 0
    
    if x <= 10000:
        crivo = CrivoEratostenes(int(x))
        return len(crivo.obter_primos())
    
    # Aproximação logarítmica integral
    # li(x) ≈ x / ln(x) * (1 + 1/ln(x) + 2/(ln(x))^2)
    log_x = math.log(x)
    return int(x / log_x * (1 + 1/log_x + 2/(log_x**2)))


def primo_n(n: int) -> int:
    """
    Retorna o n-ésimo primo.
    
    Args:
        n: Índice (1-indexado)
        
    Returns:
        n-ésimo número primo
    """
    if n <= 0:
        raise ValueError("n deve ser positivo")
    
    # Limite superior aproximado
    if n < 6:
        limite = 15
    else:
        limite = int(n * (math.log(n) + math.log(math.log(n)) + 2))
    
    crivo = CrivoEratostenes(limite)
    primos = crivo.obter_primos()
    
    if n <= len(primos):
        return primos[n - 1]
    
    raise ValueError(f"Não foi possível encontrar o {n}-ésimo primo")
