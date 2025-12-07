# Sistema de Análise de Bolsa de Valores - B3

**Autor:** Luiz Tiago Wilcke  
**Data:** 2025-12-07

---

## 📋 Descrição

Sistema avançado em Python para análise e previsão de ativos da **Bolsa de Valores Brasileira (B3)**, combinando:

- **Teoria dos Números** (Fibonacci, primos, função Zeta)
- **Equações Diferenciais** (ODEs, SDEs, Heston, Merton)
- **Séries Temporais** (ARIMA, GARCH, Wavelets)
- **Estatística Avançada** (VaR, Sharpe, Bayesiana)
- **Modelos Financeiros** (Black-Scholes, Markowitz)

---

## 🚀 Uso

```bash
cd AnaliseBolsa
python3 main.py
```

---

## 📊 Ativos Analisados (B3)

| Código | Nome | Setor |
|--------|------|-------|
| PETR4 | Petrobras PN | Petróleo |
| VALE3 | Vale ON | Mineração |
| ITUB4 | Itaú PN | Financeiro |
| BBDC4 | Bradesco PN | Financeiro |
| ABEV3 | Ambev ON | Bebidas |
| WEGE3 | Weg ON | Industrial |
| MGLU3 | Magazine Luiza ON | Varejo |
| RENT3 | Localiza ON | Aluguel |
| B3SA3 | B3 ON | Bolsa |
| SUZB3 | Suzano ON | Celulose |

---

## 🔬 Modelos Matemáticos

### Movimento Browniano Geométrico
```
dS = μ·S·dt + σ·S·dW
```

### Modelo de Heston (Volatilidade Estocástica)
```
dS = μ·S·dt + √v·S·dW_S
dv = κ(θ - v)dt + σ_v·√v·dW_v
```

### Merton Jump-Diffusion
```
dS/S = μdt + σdW + (J-1)dN
```

### GARCH(1,1)
```
σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}
```

### Black-Scholes
```
C = S·N(d₁) - K·e^{-rT}·N(d₂)
```

---

## 🔧 Estrutura do Projeto (25+ módulos)

```
AnaliseBolsa/
├── configuracao/
│   └── parametros.py          # Parâmetros e ativos B3
├── teoria_numeros/
│   ├── primos.py              # Crivo, Miller-Rabin
│   ├── sequencias.py          # Fibonacci, Lucas
│   └── zeta.py                # Função Zeta de Riemann
├── equacoes_diferenciais/
│   ├── odes.py                # Osciladores, Lorenz
│   ├── sdes.py                # GBM, Heston, Merton
│   └── solucionadores.py      # RK4, RK45, Euler-Maruyama
├── series_temporais/
│   ├── arima.py               # ARIMA, seleção de ordem
│   ├── garch.py               # GARCH, EGARCH
│   ├── wavelets.py            # Decomposição wavelet
│   └── filtros.py             # Kalman, Hodrick-Prescott
├── estatistica/
│   ├── descritiva.py          # Estatísticas, retornos
│   ├── inferencial.py         # Testes de hipótese
│   ├── correlacoes.py         # Pearson, Spearman
│   ├── risco.py               # VaR, CVaR, Sharpe
│   └── bayesiana.py           # MCMC, inferência
├── modelos/
│   ├── black_scholes.py       # Opções, gregas
│   ├── heston.py              # Vol. estocástica
│   ├── merton.py              # Jump-diffusion
│   └── portfolio.py           # Markowitz
├── dados/
│   ├── carregador.py          # Dados B3
│   ├── simulador.py           # Simulação
│   └── indicadores.py         # RSI, MACD, Bollinger
├── visualizacao/
│   ├── series.py              # Gráficos temporais
│   ├── distribuicoes.py       # Histogramas
│   └── correlacao.py          # Mapas de calor
├── saida/
│   ├── graficos/              # PNGs
│   └── dados/                 # TXTs
├── main.py                     # SCRIPT PRINCIPAL
└── README.md
```

---

## 📈 Saídas

### Gráficos
- Preços dos ativos B3
- Retornos e distribuição
- Previsão com intervalos de confiança
- Matriz de correlação
- Alocação do portfólio ótimo

### Métricas
- VaR 95% e 99%
- CVaR (Expected Shortfall)
- Índice de Sharpe e Sortino
- Máximo Drawdown
- Previsões probabilísticas

---

## 📚 Dependências

```
numpy>=1.24.0
scipy>=1.10.0
matplotlib>=3.7.0
```

Instalar:
```bash
pip install numpy scipy matplotlib
```

---

## 📧 Contato

**Autor:** Luiz Tiago Wilcke  
**Projeto:** Sistema de Análise de Bolsa de Valores - B3  
**Data:** 2025-12-07

---

## 📝 Licença

Projeto para fins educacionais e de pesquisa.

**Aviso:** Este sistema é uma ferramenta de análise matemática e não constitui recomendação de investimento.
