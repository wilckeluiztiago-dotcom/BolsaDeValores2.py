"""
Sistema de Análise de Bolsa de Valores - B3
Autor: Luiz Tiago Wilcke
Data: 2025-12-07

Sistema avançado para análise e previsão de ativos da B3 combinando:
- Teoria dos números (Fibonacci, primos, Zeta)
- Equações diferenciais (ODEs, SDEs, Heston, Merton)
- Séries temporais (ARIMA, GARCH, Wavelets)
- Estatística avançada (VaR, Sharpe, Bayesiana)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# Configurar caminhos
DIR_BASE = os.path.dirname(os.path.abspath(__file__))
DIR_SAIDA = os.path.join(DIR_BASE, 'saida')
DIR_GRAFICOS = os.path.join(DIR_SAIDA, 'graficos')
DIR_DADOS = os.path.join(DIR_SAIDA, 'dados')

os.makedirs(DIR_GRAFICOS, exist_ok=True)
os.makedirs(DIR_DADOS, exist_ok=True)

from configuracao.parametros import PARAMS_GERAIS, AtivosBrasil
from dados.carregador import CarregadorDados
from teoria_numeros.primos import CrivoEratostenes, AnalisadorCiclosPrimos
from teoria_numeros.sequencias import SequenciaFibonacci, AnalisadorNiveisFibonacci
from equacoes_diferenciais.sdes import MovimentoBrownianoGeometrico, MertonJumpDiffusion
from series_temporais.garch import ModeloGARCH, CalculadorVolatilidade
from estatistica.descritiva import CalculadorEstatisticas, CalculadorRetornos
from estatistica.risco import CalculadorRisco
from modelos.black_scholes import BlackScholes
from modelos.portfolio import OtimizadorMarkowitz
from visualizacao.series import VisualizadorSeries
from visualizacao.correlacao import VisualizadorCorrelacao


def imprimir_cabecalho():
    print("=" * 70)
    print("SISTEMA DE ANÁLISE DE BOLSA DE VALORES - B3")
    print("Autor: Luiz Tiago Wilcke")
    print("=" * 70)
    print()


def analisar_teoria_numeros(precos):
    """Análise usando teoria dos números."""
    print("\n" + "─" * 70)
    print("ANÁLISE COM TEORIA DOS NÚMEROS")
    print("─" * 70)
    
    # Fibonacci
    fib = SequenciaFibonacci()
    preco_max = float(np.max(precos))
    preco_min = float(np.min(precos))
    
    niveis = fib.calcular_retracao(preco_max, preco_min)
    print("\n  Níveis de Fibonacci (Retração):")
    for nome, valor in niveis.items():
        print(f"    {nome}: R$ {valor:.2f}")
    
    # Primos
    crivo = CrivoEratostenes(len(precos))
    print(f"\n  Primos até {len(precos)}: {len(crivo.obter_primos())} encontrados")
    
    analisador = AnalisadorCiclosPrimos(precos)
    ciclos = analisador.detectar_ciclos_primos(0.15)
    if ciclos:
        print("  Ciclos primos detectados (correlação > 0.15):")
        for periodo, corr in ciclos[:5]:
            print(f"    Período {periodo}: correlação = {corr:.4f}")


def simular_precos_sde(ativo):
    """Simula preços usando SDEs."""
    print("\n" + "─" * 70)
    print(f"SIMULAÇÃO SDE - {ativo.codigo} ({ativo.nome})")
    print("─" * 70)
    
    # GBM
    gbm = MovimentoBrownianoGeometrico(mu=0.12, sigma=ativo.volatilidade)
    previsao = gbm.prever(ativo.preco_inicial, horizonte_dias=21, n_simulacoes=10000)
    
    print(f"\n  Modelo: Movimento Browniano Geométrico")
    print(f"  Preço atual: R$ {previsao['preco_inicial']:.2f}")
    print(f"  Horizonte: {previsao['horizonte_dias']} dias úteis")
    print(f"\n  Previsão:")
    print(f"    Preço médio esperado: R$ {previsao['preco_medio_esperado']:.2f}")
    print(f"    Mediana: R$ {previsao['mediana']:.2f}")
    print(f"    IC 90%: [R$ {previsao['percentil_5']:.2f}, R$ {previsao['percentil_95']:.2f}]")
    print(f"    Probabilidade de alta: {previsao['prob_alta']*100:.1f}%")
    print(f"    Retorno esperado: {previsao['retorno_esperado_pct']:.2f}%")
    
    # Merton Jump-Diffusion
    merton = MertonJumpDiffusion(mu=0.10, sigma=ativo.volatilidade * 0.8,
                                  lambda_salto=0.5, mu_salto=-0.03, sigma_salto=0.08)
    prev_salto = merton.prever_com_saltos(ativo.preco_inicial, horizonte_dias=21)
    
    print(f"\n  Modelo: Merton Jump-Diffusion (com saltos)")
    print(f"    Preço médio: R$ {prev_salto['preco_medio']:.2f}")
    print(f"    IC 98%: [R$ {prev_salto['percentil_1']:.2f}, R$ {prev_salto['percentil_99']:.2f}]")
    print(f"    Prob. crash >10%: {prev_salto['prob_crash_10pct']*100:.2f}%")
    print(f"    Prob. rally >10%: {prev_salto['prob_rally_10pct']*100:.2f}%")
    
    return previsao


def analisar_volatilidade(retornos, codigo):
    """Análise de volatilidade com GARCH."""
    print("\n" + "─" * 70)
    print(f"ANÁLISE DE VOLATILIDADE - {codigo}")
    print("─" * 70)
    
    # GARCH(1,1)
    garch = ModeloGARCH(p=1, q=1)
    resultado = garch.ajustar(retornos)
    
    print(f"\n  Modelo: GARCH(1,1)")
    print(f"    ω (omega): {resultado.omega:.8f}")
    print(f"    α (ARCH):  {resultado.alpha[0]:.4f}")
    print(f"    β (GARCH): {resultado.beta[0]:.4f}")
    print(f"    Persistência: {resultado.persistencia:.4f}")
    
    previsao = garch.prever(5)
    print(f"\n  Previsão de volatilidade:")
    for i, vol in enumerate(previsao.volatilidade):
        print(f"    Dia {i+1}: {vol*100:.2f}%")
    print(f"    Volatilidade longo prazo: {previsao.volatilidade_longo_prazo*100:.2f}%")
    
    return resultado


def calcular_metricas_risco(retornos, precos, codigo):
    """Calcula métricas de risco."""
    print("\n" + "─" * 70)
    print(f"MÉTRICAS DE RISCO - {codigo}")
    print("─" * 70)
    
    calc = CalculadorRisco(taxa_livre_risco=0.13)
    metricas = calc.calcular_todas(retornos, precos)
    
    print(f"\n  Value at Risk:")
    print(f"    VaR 95%: {metricas.var_95*100:.2f}%")
    print(f"    VaR 99%: {metricas.var_99*100:.2f}%")
    print(f"    CVaR 95%: {metricas.cvar_95*100:.2f}%")
    
    print(f"\n  Índices de Performance:")
    print(f"    Sharpe: {metricas.sharpe:.4f}")
    print(f"    Sortino: {metricas.sortino:.4f}")
    print(f"    Calmar: {metricas.calmar:.4f}")
    
    print(f"\n  Drawdown:")
    print(f"    Máximo Drawdown: {metricas.max_drawdown*100:.2f}%")
    
    return metricas


def precificar_opcao(S, codigo):
    """Precifica opção usando Black-Scholes."""
    print("\n" + "─" * 70)
    print(f"PRECIFICAÇÃO DE OPÇÕES - {codigo}")
    print("─" * 70)
    
    K = S * 1.05  # Strike 5% acima
    T = 30/365    # 30 dias
    r = 0.13      # SELIC
    sigma = 0.30  # Volatilidade
    
    bs = BlackScholes(S, K, T, r, sigma)
    gregas = bs.calcular_todas_gregas()
    
    print(f"\n  Parâmetros:")
    print(f"    Spot: R$ {S:.2f}")
    print(f"    Strike: R$ {K:.2f}")
    print(f"    Vencimento: 30 dias")
    print(f"    Taxa livre risco: {r*100:.1f}%")
    print(f"    Volatilidade: {sigma*100:.1f}%")
    
    print(f"\n  Preços:")
    print(f"    Call: R$ {gregas.preco_call:.4f}")
    print(f"    Put: R$ {gregas.preco_put:.4f}")
    
    print(f"\n  Gregas:")
    print(f"    Delta (Call): {gregas.delta_call:.4f}")
    print(f"    Gamma: {gregas.gamma:.6f}")
    print(f"    Theta (Call): R$ {gregas.theta_call:.4f}/dia")
    print(f"    Vega: R$ {gregas.vega:.4f}/1% vol")
    
    return gregas


def otimizar_portfolio(dados_ativos):
    """Otimiza portfólio usando Markowitz."""
    print("\n" + "─" * 70)
    print("OTIMIZAÇÃO DE PORTFÓLIO - MARKOWITZ")
    print("─" * 70)
    
    # Montar matriz de retornos
    codigos = list(dados_ativos.keys())[:5]  # Top 5 ativos
    min_len = min(len(dados_ativos[c]['retornos']) for c in codigos)
    retornos = np.column_stack([dados_ativos[c]['retornos'][:min_len] for c in codigos])
    
    otimizador = OtimizadorMarkowitz(retornos)
    
    # Mínima variância
    port_mv = otimizador.portfolio_minima_variancia()
    print(f"\n  Portfólio Mínima Variância:")
    print(f"    Retorno esperado: {port_mv.retorno_esperado*100:.2f}%")
    print(f"    Volatilidade: {port_mv.volatilidade*100:.2f}%")
    print(f"    Sharpe: {port_mv.sharpe:.4f}")
    print(f"    Pesos:")
    for i, codigo in enumerate(codigos):
        print(f"      {codigo}: {port_mv.pesos[i]*100:.1f}%")
    
    # Máximo Sharpe
    port_sharpe = otimizador.portfolio_maximo_sharpe()
    print(f"\n  Portfólio Tangente (Max Sharpe):")
    print(f"    Retorno esperado: {port_sharpe.retorno_esperado*100:.2f}%")
    print(f"    Volatilidade: {port_sharpe.volatilidade*100:.2f}%")
    print(f"    Sharpe: {port_sharpe.sharpe:.4f}")
    print(f"    Pesos:")
    for i, codigo in enumerate(codigos):
        print(f"      {codigo}: {port_sharpe.pesos[i]*100:.1f}%")
    
    return port_sharpe, codigos


def gerar_graficos(dados_ativos, previsao_gbm, resultado_garch, port_otimo, codigos):
    """Gera todos os gráficos."""
    print("\n" + "─" * 70)
    print("GERANDO GRÁFICOS")
    print("─" * 70)
    
    vis_series = VisualizadorSeries()
    vis_corr = VisualizadorCorrelacao()
    
    # 1. Preços dos ativos
    vis_series.plotar_precos(dados_ativos, "Preços - Ativos B3",
                             os.path.join(DIR_GRAFICOS, 'precos_b3.png'))
    print(f"  ✓ Salvo: precos_b3.png")
    
    # 2. Retornos
    codigo_principal = list(dados_ativos.keys())[0]
    vis_series.plotar_retornos(dados_ativos[codigo_principal]['retornos'],
                               f"Retornos - {codigo_principal}",
                               os.path.join(DIR_GRAFICOS, 'retornos.png'))
    print(f"  ✓ Salvo: retornos.png")
    
    # 3. Previsão
    precos = dados_ativos[codigo_principal]['precos']
    gbm = MovimentoBrownianoGeometrico(mu=0.12, sigma=0.30)
    resultado = gbm.simular(precos[-1], T=21/252, n_passos=21, n_simulacoes=1000)
    vis_series.plotar_previsao(precos, resultado.media, 
                               resultado.percentil_5, resultado.percentil_95,
                               f"Previsão - {codigo_principal}",
                               os.path.join(DIR_GRAFICOS, 'previsao.png'))
    print(f"  ✓ Salvo: previsao.png")
    
    # 4. Correlação
    min_len = min(len(dados_ativos[c]['retornos']) for c in codigos)
    retornos_matriz = np.column_stack([dados_ativos[c]['retornos'][:min_len] for c in codigos])
    corr = np.corrcoef(retornos_matriz.T)
    vis_corr.plotar_matriz_correlacao(corr, codigos, "Correlação - B3",
                                       os.path.join(DIR_GRAFICOS, 'correlacao.png'))
    print(f"  ✓ Salvo: correlacao.png")
    
    # 5. Pesos do portfólio
    vis_corr.plotar_pesos_portfolio(port_otimo.pesos, codigos, "Alocação Ótima",
                                     os.path.join(DIR_GRAFICOS, 'portfolio.png'))
    print(f"  ✓ Salvo: portfolio.png")


def salvar_resultados(dados_ativos, metricas):
    """Salva resultados numéricos."""
    print("\n" + "─" * 70)
    print("SALVANDO RESULTADOS NUMÉRICOS")
    print("─" * 70)
    
    # Estatísticas por ativo
    with open(os.path.join(DIR_DADOS, 'estatisticas.txt'), 'w') as f:
        f.write("ESTATÍSTICAS DOS ATIVOS DA B3\n")
        f.write("=" * 50 + "\n\n")
        
        for codigo, dados in dados_ativos.items():
            retornos = dados['retornos']
            stats = CalculadorEstatisticas.calcular(retornos)
            
            f.write(f"{codigo} - {dados['nome']}\n")
            f.write("-" * 40 + "\n")
            f.write(f"  Média diária:      {stats.media*100:.6f}%\n")
            f.write(f"  Desvio padrão:     {stats.desvio_padrao*100:.6f}%\n")
            f.write(f"  Assimetria:        {stats.assimetria:.6f}\n")
            f.write(f"  Curtose:           {stats.curtose:.6f}\n")
            f.write(f"  Mínimo:            {stats.minimo*100:.6f}%\n")
            f.write(f"  Máximo:            {stats.maximo*100:.6f}%\n")
            f.write("\n")
    
    print(f"  ✓ Salvo: estatisticas.txt")


def main():
    """Função principal."""
    np.random.seed(PARAMS_GERAIS.semente_aleatoria)
    
    imprimir_cabecalho()
    
    # Simular dados dos ativos da B3
    print("Simulando dados de ativos da B3...")
    ativos = AtivosBrasil.obter_todos()[:5]  # Top 5
    dados_ativos = {}
    
    for ativo in ativos:
        dados = CarregadorDados.simular_dados(ativo.codigo, n_dias=252)
        retornos = CalculadorRetornos.retorno_log(dados.fechamento)
        dados_ativos[ativo.codigo] = {
            'nome': ativo.nome,
            'precos': dados.fechamento,
            'retornos': retornos
        }
        print(f"  ✓ {ativo.codigo}: {len(dados.fechamento)} dias")
    
    # Ativo principal para análises detalhadas
    ativo_principal = ativos[0]
    codigo_principal = ativo_principal.codigo
    precos = dados_ativos[codigo_principal]['precos']
    retornos = dados_ativos[codigo_principal]['retornos']
    
    # Análises
    analisar_teoria_numeros(precos)
    previsao_gbm = simular_precos_sde(ativo_principal)
    resultado_garch = analisar_volatilidade(retornos, codigo_principal)
    metricas = calcular_metricas_risco(retornos, precos, codigo_principal)
    precificar_opcao(precos[-1], codigo_principal)
    port_otimo, codigos = otimizar_portfolio(dados_ativos)
    
    # Gráficos e resultados
    gerar_graficos(dados_ativos, previsao_gbm, resultado_garch, port_otimo, codigos)
    salvar_resultados(dados_ativos, metricas)
    
    print("\n" + "=" * 70)
    print("RESUMO DA EXECUÇÃO")
    print("=" * 70)
    print(f"\n  ✓ Análises completadas para {len(dados_ativos)} ativos da B3")
    print(f"  ✓ Gráficos salvos em: {DIR_GRAFICOS}")
    print(f"  ✓ Dados numéricos em: {DIR_DADOS}")
    print("\n" + "=" * 70)
    print("✅ Sistema executado com sucesso!")
    print("=" * 70)


if __name__ == "__main__":
    main()
