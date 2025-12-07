"""Visualização de Distribuições"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

class VisualizadorDistribuicoes:
    """Visualiza distribuições de retornos."""
    
    def plotar_histograma_retornos(self, retornos: np.ndarray, titulo: str = "Distribuição",
                                    caminho: str = None):
        fig, ax = plt.subplots(figsize=(12, 8))
        
        ax.hist(retornos, bins=50, density=True, alpha=0.7, color='#2ca02c', edgecolor='black')
        
        x = np.linspace(retornos.min(), retornos.max(), 100)
        ax.plot(x, norm.pdf(x, retornos.mean(), retornos.std()), 'r-', lw=2, 
                label='Normal Ajustada')
        
        ax.axvline(retornos.mean(), color='blue', linestyle='--', label=f'Média: {retornos.mean():.4f}')
        ax.set_title(titulo, fontsize=16, fontweight='bold')
        ax.set_xlabel('Retorno', fontsize=12)
        ax.set_ylabel('Densidade', fontsize=12)
        ax.legend()
        
        plt.tight_layout()
        if caminho:
            plt.savefig(caminho, dpi=150)
        plt.close()
        return fig
    
    def plotar_qqplot(self, retornos: np.ndarray, titulo: str = "Q-Q Plot",
                      caminho: str = None):
        fig, ax = plt.subplots(figsize=(10, 10))
        
        retornos_ord = np.sort(retornos)
        n = len(retornos)
        teorico = norm.ppf(np.arange(1, n+1) / (n+1))
        
        ax.scatter(teorico, retornos_ord, alpha=0.5, s=10)
        ax.plot([teorico.min(), teorico.max()], [teorico.min() * retornos.std() + retornos.mean(),
                teorico.max() * retornos.std() + retornos.mean()], 'r--', lw=2)
        
        ax.set_title(titulo, fontsize=16, fontweight='bold')
        ax.set_xlabel('Quantis Teóricos', fontsize=12)
        ax.set_ylabel('Quantis Amostrais', fontsize=12)
        
        plt.tight_layout()
        if caminho:
            plt.savefig(caminho, dpi=150)
        plt.close()
        return fig
