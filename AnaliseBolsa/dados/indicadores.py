"""Indicadores Técnicos"""
import numpy as np

class IndicadoresTecnicos:
    """Indicadores técnicos para análise de ativos."""
    
    @staticmethod
    def media_movel_simples(precos: np.ndarray, janela: int = 20) -> np.ndarray:
        kernel = np.ones(janela) / janela
        return np.convolve(precos, kernel, mode='valid')
    
    @staticmethod
    def media_movel_exponencial(precos: np.ndarray, janela: int = 20) -> np.ndarray:
        alpha = 2 / (janela + 1)
        ema = np.zeros(len(precos))
        ema[0] = precos[0]
        for i in range(1, len(precos)):
            ema[i] = alpha * precos[i] + (1 - alpha) * ema[i-1]
        return ema
    
    @staticmethod
    def rsi(precos: np.ndarray, janela: int = 14) -> np.ndarray:
        """Relative Strength Index."""
        deltas = np.diff(precos)
        ganhos = np.where(deltas > 0, deltas, 0)
        perdas = np.where(deltas < 0, -deltas, 0)
        
        media_ganhos = np.convolve(ganhos, np.ones(janela)/janela, mode='valid')
        media_perdas = np.convolve(perdas, np.ones(janela)/janela, mode='valid')
        
        rs = media_ganhos / (media_perdas + 1e-10)
        rsi = 100 - 100 / (1 + rs)
        
        return np.concatenate([np.full(janela, 50), rsi])
    
    @staticmethod
    def macd(precos: np.ndarray, rapida: int = 12, lenta: int = 26, sinal: int = 9) -> tuple:
        """MACD - Moving Average Convergence Divergence."""
        ema_rapida = IndicadoresTecnicos.media_movel_exponencial(precos, rapida)
        ema_lenta = IndicadoresTecnicos.media_movel_exponencial(precos, lenta)
        macd_line = ema_rapida - ema_lenta
        signal_line = IndicadoresTecnicos.media_movel_exponencial(macd_line, sinal)
        histograma = macd_line - signal_line
        return macd_line, signal_line, histograma
    
    @staticmethod
    def bandas_bollinger(precos: np.ndarray, janela: int = 20, n_std: float = 2) -> tuple:
        """Bandas de Bollinger."""
        media = np.convolve(precos, np.ones(janela)/janela, mode='valid')
        std = np.array([np.std(precos[i:i+janela]) for i in range(len(precos)-janela+1)])
        
        superior = media + n_std * std
        inferior = media - n_std * std
        
        pad = np.full(janela-1, np.nan)
        return (np.concatenate([pad, media]), np.concatenate([pad, superior]), 
                np.concatenate([pad, inferior]))
    
    @staticmethod
    def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, janela: int = 14) -> np.ndarray:
        """Average True Range."""
        tr1 = high - low
        tr2 = np.abs(high - np.roll(close, 1))
        tr3 = np.abs(low - np.roll(close, 1))
        tr = np.maximum(tr1, np.maximum(tr2, tr3))
        tr[0] = tr1[0]
        return IndicadoresTecnicos.media_movel_exponencial(tr, janela)
