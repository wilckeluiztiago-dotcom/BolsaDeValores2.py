"""
Inferência Bayesiana
Autor: Luiz Tiago Wilcke
"""
import numpy as np
from dataclasses import dataclass

@dataclass
class ResultadoBayesiano:
    posterior_media: float
    posterior_std: float
    intervalo_credibilidade: tuple
    amostras: np.ndarray

class InferenciaBayesiana:
    """Inferência bayesiana para parâmetros financeiros."""
    
    @staticmethod
    def estimar_media_normal(dados: np.ndarray, prior_mu: float = 0, 
                             prior_sigma: float = 1, sigma_conhecida: float = None) -> ResultadoBayesiano:
        """Estima média com prior normal conjugado."""
        n = len(dados)
        x_bar = np.mean(dados)
        
        if sigma_conhecida is None:
            sigma_conhecida = np.std(dados)
        
        precisao_prior = 1 / prior_sigma**2
        precisao_dados = n / sigma_conhecida**2
        
        precisao_post = precisao_prior + precisao_dados
        media_post = (precisao_prior * prior_mu + precisao_dados * x_bar) / precisao_post
        sigma_post = 1 / np.sqrt(precisao_post)
        
        amostras = np.random.normal(media_post, sigma_post, 5000)
        
        return ResultadoBayesiano(
            posterior_media=media_post,
            posterior_std=sigma_post,
            intervalo_credibilidade=(np.percentile(amostras, 2.5), np.percentile(amostras, 97.5)),
            amostras=amostras
        )
    
    @staticmethod
    def metropolis_hastings(log_posterior: callable, x0: float, 
                           n_iter: int = 5000, proposta_std: float = 0.1) -> np.ndarray:
        """MCMC com Metropolis-Hastings."""
        amostras = np.zeros(n_iter)
        amostras[0] = x0
        x_atual = x0
        
        for i in range(1, n_iter):
            x_proposta = x_atual + np.random.normal(0, proposta_std)
            log_alpha = log_posterior(x_proposta) - log_posterior(x_atual)
            
            if np.log(np.random.random()) < log_alpha:
                x_atual = x_proposta
            
            amostras[i] = x_atual
        
        return amostras[1000:]  # Burn-in
