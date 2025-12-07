"""
Solucionadores Numéricos para ODEs e SDEs
Autor: Luiz Tiago Wilcke
Data: 2025-12-07

Implementa:
- Runge-Kutta 4ª ordem (RK4)
- Runge-Kutta adaptativo (RK45, Dormand-Prince)
- Euler-Maruyama para SDEs
- Milstein para SDEs
"""

import numpy as np
from typing import Callable, Tuple, List
from dataclasses import dataclass


@dataclass
class ResultadoODE:
    """Resultado de integração de ODE."""
    tempos: np.ndarray
    solucao: np.ndarray  # (n_passos, dim)
    n_avaliacoes: int
    sucesso: bool
    mensagem: str


class RungeKutta4:
    """
    Método de Runge-Kutta de 4ª ordem (clássico).
    
    Ordem de precisão: O(h⁴)
    """
    
    def __init__(self, f: Callable[[float, np.ndarray], np.ndarray]):
        """
        Args:
            f: Função f(t, y) que retorna dy/dt
        """
        self.f = f
        self.n_avaliacoes = 0
    
    def passo(self, t: float, y: np.ndarray, h: float) -> np.ndarray:
        """
        Um passo do RK4.
        
        Args:
            t: Tempo atual
            y: Estado atual
            h: Tamanho do passo
            
        Returns:
            Novo estado y(t+h)
        """
        k1 = self.f(t, y)
        k2 = self.f(t + h/2, y + h/2 * k1)
        k3 = self.f(t + h/2, y + h/2 * k2)
        k4 = self.f(t + h, y + h * k3)
        
        self.n_avaliacoes += 4
        
        return y + (h/6) * (k1 + 2*k2 + 2*k3 + k4)
    
    def resolver(self, y0: np.ndarray, t_span: Tuple[float, float],
                 n_passos: int = 1000) -> ResultadoODE:
        """
        Resolve ODE no intervalo especificado.
        
        Args:
            y0: Condição inicial
            t_span: (t_inicial, t_final)
            n_passos: Número de passos
            
        Returns:
            ResultadoODE
        """
        t0, tf = t_span
        h = (tf - t0) / n_passos
        
        tempos = np.linspace(t0, tf, n_passos + 1)
        solucao = np.zeros((n_passos + 1, len(y0)))
        solucao[0] = y0
        
        self.n_avaliacoes = 0
        
        for i in range(n_passos):
            solucao[i + 1] = self.passo(tempos[i], solucao[i], h)
        
        return ResultadoODE(
            tempos=tempos,
            solucao=solucao,
            n_avaliacoes=self.n_avaliacoes,
            sucesso=True,
            mensagem="OK"
        )


class RungeKutta45:
    """
    Método de Runge-Kutta-Fehlberg (RK45) com controle adaptativo de passo.
    
    Usa par embutido de ordens 4 e 5 para estimativa de erro.
    Coeficientes de Dormand-Prince.
    """
    
    # Coeficientes de Dormand-Prince
    C = np.array([0, 1/5, 3/10, 4/5, 8/9, 1, 1])
    
    A = np.array([
        [0, 0, 0, 0, 0, 0],
        [1/5, 0, 0, 0, 0, 0],
        [3/40, 9/40, 0, 0, 0, 0],
        [44/45, -56/15, 32/9, 0, 0, 0],
        [19372/6561, -25360/2187, 64448/6561, -212/729, 0, 0],
        [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656, 0],
        [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84]
    ])
    
    # Coeficientes para ordem 5 (solução)
    B5 = np.array([35/384, 0, 500/1113, 125/192, -2187/6784, 11/84, 0])
    
    # Coeficientes para ordem 4 (estimativa de erro)
    B4 = np.array([5179/57600, 0, 7571/16695, 393/640, -92097/339200, 187/2100, 1/40])
    
    def __init__(self, f: Callable[[float, np.ndarray], np.ndarray],
                 rtol: float = 1e-6, atol: float = 1e-9):
        """
        Args:
            f: Função f(t, y) que retorna dy/dt
            rtol: Tolerância relativa
            atol: Tolerância absoluta
        """
        self.f = f
        self.rtol = rtol
        self.atol = atol
        self.n_avaliacoes = 0
    
    def estimar_erro(self, k: List[np.ndarray], h: float) -> float:
        """Estima erro local usando diferença entre ordens 4 e 5."""
        erro_vec = h * sum((self.B5[i] - self.B4[i]) * k[i] for i in range(7))
        return np.max(np.abs(erro_vec))
    
    def resolver(self, y0: np.ndarray, t_span: Tuple[float, float],
                 h_inicial: float = None, h_min: float = 1e-12,
                 h_max: float = None, max_passos: int = 100000) -> ResultadoODE:
        """
        Resolve ODE com passo adaptativo.
        
        Args:
            y0: Condição inicial
            t_span: (t_inicial, t_final)
            h_inicial: Passo inicial (se None, estimado automaticamente)
            h_min: Passo mínimo
            h_max: Passo máximo
            max_passos: Número máximo de passos
            
        Returns:
            ResultadoODE
        """
        t0, tf = t_span
        
        if h_inicial is None:
            h_inicial = (tf - t0) / 100
        if h_max is None:
            h_max = (tf - t0) / 10
        
        tempos = [t0]
        solucao = [y0.copy()]
        
        t = t0
        y = y0.copy()
        h = h_inicial
        
        self.n_avaliacoes = 0
        n_passos = 0
        
        while t < tf and n_passos < max_passos:
            # Limitar h para não ultrapassar tf
            h = min(h, tf - t)
            
            # Calcular os k's
            k = [None] * 7
            k[0] = self.f(t, y)
            
            for i in range(1, 7):
                t_i = t + self.C[i] * h
                y_i = y + h * sum(self.A[i, j] * k[j] for j in range(i) if k[j] is not None)
                k[i] = self.f(t_i, y_i)
            
            self.n_avaliacoes += 7
            
            # Solução de ordem 5
            y_novo = y + h * sum(self.B5[i] * k[i] for i in range(7))
            
            # Estimar erro
            erro = self.estimar_erro(k, h)
            
            # Tolerância
            tol = self.atol + self.rtol * np.max(np.abs(y_novo))
            
            if erro <= tol:
                # Aceitar passo
                t = t + h
                y = y_novo
                tempos.append(t)
                solucao.append(y.copy())
                n_passos += 1
            
            # Ajustar passo
            if erro > 0:
                fator = 0.9 * (tol / erro) ** 0.2
                fator = max(0.1, min(fator, 5.0))
            else:
                fator = 5.0
            
            h = h * fator
            h = max(h_min, min(h, h_max))
        
        sucesso = t >= tf - 1e-10
        
        return ResultadoODE(
            tempos=np.array(tempos),
            solucao=np.array(solucao),
            n_avaliacoes=self.n_avaliacoes,
            sucesso=sucesso,
            mensagem="OK" if sucesso else f"Máximo de passos ({max_passos}) atingido"
        )


class EulerMaruyama:
    """
    Método de Euler-Maruyama para SDEs.
    
    dX = a(X,t)dt + b(X,t)dW
    
    X_{n+1} = X_n + a(X_n, t_n)*dt + b(X_n, t_n)*ΔW_n
    
    Convergência forte: O(√dt)
    """
    
    def __init__(self, drift: Callable[[float, np.ndarray], np.ndarray],
                 difusao: Callable[[float, np.ndarray], np.ndarray]):
        """
        Args:
            drift: Função a(t, X) - termo determinístico
            difusao: Função b(t, X) - termo estocástico
        """
        self.drift = drift
        self.difusao = difusao
    
    def resolver(self, X0: np.ndarray, t_span: Tuple[float, float],
                 n_passos: int = 1000, n_trajetorias: int = 1,
                 semente: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Resolve SDE.
        
        Args:
            X0: Condição inicial
            t_span: (t_inicial, t_final)
            n_passos: Número de passos
            n_trajetorias: Número de trajetórias Monte Carlo
            semente: Semente para reprodutibilidade
            
        Returns:
            (tempos, trajetorias) onde trajetorias tem shape (n_trajetorias, n_passos+1, dim)
        """
        if semente is not None:
            np.random.seed(semente)
        
        t0, tf = t_span
        dt = (tf - t0) / n_passos
        sqrt_dt = np.sqrt(dt)
        
        tempos = np.linspace(t0, tf, n_passos + 1)
        dim = len(X0)
        
        trajetorias = np.zeros((n_trajetorias, n_passos + 1, dim))
        trajetorias[:, 0, :] = X0
        
        for k in range(n_trajetorias):
            X = X0.copy()
            
            for i in range(n_passos):
                t = tempos[i]
                
                dW = np.random.normal(0, sqrt_dt, dim)
                
                a = self.drift(t, X)
                b = self.difusao(t, X)
                
                X = X + a * dt + b * dW
                trajetorias[k, i + 1, :] = X
        
        return tempos, trajetorias


class Milstein:
    """
    Método de Milstein para SDEs escalares.
    
    Inclui termo de correção para melhor convergência.
    
    X_{n+1} = X_n + a*dt + b*ΔW + 0.5*b*b'*(ΔW² - dt)
    
    Convergência forte: O(dt)
    """
    
    def __init__(self, drift: Callable[[float, float], float],
                 difusao: Callable[[float, float], float],
                 d_difusao: Callable[[float, float], float] = None):
        """
        Args:
            drift: Função a(t, X)
            difusao: Função b(t, X)
            d_difusao: Derivada de b em relação a X (se None, calculada numericamente)
        """
        self.drift = drift
        self.difusao = difusao
        self.d_difusao = d_difusao
    
    def _derivada_numerica(self, t: float, X: float, eps: float = 1e-6) -> float:
        """Calcula db/dX numericamente."""
        return (self.difusao(t, X + eps) - self.difusao(t, X - eps)) / (2 * eps)
    
    def resolver(self, X0: float, t_span: Tuple[float, float],
                 n_passos: int = 1000, n_trajetorias: int = 1,
                 semente: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Resolve SDE escalar.
        
        Returns:
            (tempos, trajetorias) onde trajetorias tem shape (n_trajetorias, n_passos+1)
        """
        if semente is not None:
            np.random.seed(semente)
        
        t0, tf = t_span
        dt = (tf - t0) / n_passos
        sqrt_dt = np.sqrt(dt)
        
        tempos = np.linspace(t0, tf, n_passos + 1)
        trajetorias = np.zeros((n_trajetorias, n_passos + 1))
        trajetorias[:, 0] = X0
        
        for k in range(n_trajetorias):
            X = X0
            
            for i in range(n_passos):
                t = tempos[i]
                
                dW = np.random.normal(0, sqrt_dt)
                
                a = self.drift(t, X)
                b = self.difusao(t, X)
                
                if self.d_difusao is not None:
                    db = self.d_difusao(t, X)
                else:
                    db = self._derivada_numerica(t, X)
                
                # Termo de Milstein
                X = X + a * dt + b * dW + 0.5 * b * db * (dW**2 - dt)
                trajetorias[k, i + 1] = X
        
        return tempos, trajetorias


def resolver_ode(f: Callable, y0: np.ndarray, T: float, 
                 metodo: str = 'rk4', **kwargs) -> ResultadoODE:
    """
    Interface unificada para resolução de ODEs.
    
    Args:
        f: Função f(t, y)
        y0: Condição inicial
        T: Tempo final (t0 = 0)
        metodo: 'rk4' ou 'rk45'
        **kwargs: Argumentos adicionais para o solver
        
    Returns:
        ResultadoODE
    """
    if metodo == 'rk4':
        solver = RungeKutta4(f)
        return solver.resolver(y0, (0, T), **kwargs)
    elif metodo == 'rk45':
        solver = RungeKutta45(f, **{k: v for k, v in kwargs.items() 
                                    if k in ['rtol', 'atol']})
        return solver.resolver(y0, (0, T), **{k: v for k, v in kwargs.items()
                                              if k not in ['rtol', 'atol']})
    else:
        raise ValueError(f"Método '{metodo}' não reconhecido. Use 'rk4' ou 'rk45'.")
