"""Visualização de Correlações e Portfólio"""
import numpy as np
import matplotlib.pyplot as plt

class VisualizadorCorrelacao:
    """Visualiza matrizes de correlação e portfólios."""
    
    def plotar_matriz_correlacao(self, matriz: np.ndarray, labels: list,
                                  titulo: str = "Matriz de Correlação", caminho: str = None):
        fig, ax = plt.subplots(figsize=(12, 10))
        
        im = ax.imshow(matriz, cmap='RdYlGn', vmin=-1, vmax=1)
        
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_yticklabels(labels)
        
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f'{matriz[i,j]:.2f}', ha='center', va='center',
                        color='black' if abs(matriz[i,j]) < 0.5 else 'white')
        
        plt.colorbar(im, ax=ax, label='Correlação')
        ax.set_title(titulo, fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        if caminho:
            plt.savefig(caminho, dpi=150)
        plt.close()
        return fig
    
    def plotar_fronteira_eficiente(self, volatilidades: np.ndarray, retornos: np.ndarray,
                                    vol_otimo: float = None, ret_otimo: float = None,
                                    titulo: str = "Fronteira Eficiente", caminho: str = None):
        fig, ax = plt.subplots(figsize=(12, 8))
        
        ax.plot(volatilidades * 100, retornos * 100, 'b-', linewidth=2, label='Fronteira Eficiente')
        
        if vol_otimo and ret_otimo:
            ax.scatter([vol_otimo * 100], [ret_otimo * 100], color='red', s=200, 
                       marker='*', zorder=5, label='Portfólio Ótimo')
        
        ax.set_title(titulo, fontsize=16, fontweight='bold')
        ax.set_xlabel('Volatilidade (%)', fontsize=12)
        ax.set_ylabel('Retorno Esperado (%)', fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if caminho:
            plt.savefig(caminho, dpi=150)
        plt.close()
        return fig
    
    def plotar_pesos_portfolio(self, pesos: np.ndarray, labels: list,
                                titulo: str = "Alocação do Portfólio", caminho: str = None):
        fig, ax = plt.subplots(figsize=(10, 10))
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(pesos)))
        wedges, texts, autotexts = ax.pie(pesos, labels=labels, autopct='%1.1f%%',
                                           colors=colors, startangle=90)
        
        ax.set_title(titulo, fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        if caminho:
            plt.savefig(caminho, dpi=150)
        plt.close()
        return fig
