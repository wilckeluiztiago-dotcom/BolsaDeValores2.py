"""Visualização de Séries Temporais"""
import numpy as np
import matplotlib.pyplot as plt

class VisualizadorSeries:
    """Visualiza séries temporais de preços."""
    
    def __init__(self, estilo: str = 'seaborn-v0_8-darkgrid'):
        try:
            plt.style.use(estilo)
        except:
            plt.style.use('ggplot')
        self.cores = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    def plotar_precos(self, precos: dict, titulo: str = "Preços - B3",
                      caminho: str = None):
        """Plota múltiplas séries de preços."""
        fig, ax = plt.subplots(figsize=(14, 8))
        
        for i, (codigo, dados) in enumerate(precos.items()):
            cor = self.cores[i % len(self.cores)]
            ax.plot(dados['precos'], label=f"{codigo} - {dados['nome']}", 
                    color=cor, linewidth=1.5)
        
        ax.set_title(titulo, fontsize=16, fontweight='bold')
        ax.set_xlabel('Dias', fontsize=12)
        ax.set_ylabel('Preço (R$)', fontsize=12)
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if caminho:
            plt.savefig(caminho, dpi=150, bbox_inches='tight')
        plt.close()
        return fig
    
    def plotar_retornos(self, retornos: np.ndarray, titulo: str = "Retornos",
                        caminho: str = None):
        """Plota série de retornos."""
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        axes[0].plot(retornos, color='#1f77b4', linewidth=0.8)
        axes[0].set_title(f'{titulo} - Série Temporal', fontsize=14)
        axes[0].set_ylabel('Retorno')
        axes[0].axhline(0, color='red', linestyle='--', alpha=0.5)
        
        axes[1].hist(retornos, bins=50, density=True, alpha=0.7, color='#2ca02c')
        axes[1].set_title(f'{titulo} - Distribuição', fontsize=14)
        axes[1].set_xlabel('Retorno')
        axes[1].set_ylabel('Densidade')
        
        plt.tight_layout()
        if caminho:
            plt.savefig(caminho, dpi=150, bbox_inches='tight')
        plt.close()
        return fig
    
    def plotar_previsao(self, historico: np.ndarray, previsao: np.ndarray,
                        ic_inferior: np.ndarray, ic_superior: np.ndarray,
                        titulo: str = "Previsão", caminho: str = None):
        """Plota previsão com intervalos de confiança."""
        fig, ax = plt.subplots(figsize=(14, 8))
        
        n_hist = len(historico)
        t_hist = np.arange(n_hist)
        t_prev = np.arange(n_hist, n_hist + len(previsao))
        
        ax.plot(t_hist, historico, 'b-', label='Histórico', linewidth=1.5)
        ax.plot(t_prev, previsao, 'r-', label='Previsão', linewidth=2)
        ax.fill_between(t_prev, ic_inferior, ic_superior, alpha=0.3, color='red',
                        label='IC 95%')
        
        ax.set_title(titulo, fontsize=16, fontweight='bold')
        ax.set_xlabel('Dias', fontsize=12)
        ax.set_ylabel('Preço (R$)', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if caminho:
            plt.savefig(caminho, dpi=150, bbox_inches='tight')
        plt.close()
        return fig
