# coleta_completa.py
import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import os
import yfinance as yf
from sklearn.linear_model import LinearRegression
import numpy as np
import smtplib
from email.message import EmailMessage
import plotly.express as px
import plotly.graph_objects as go
import webbrowser
from threading import Timer

try:
    import dash
    from dash import dcc, html
    DASH_AVAILABLE = True
except Exception:
    DASH_AVAILABLE = False

plt.style.use('ggplot')
sns.set(style="whitegrid")
OUT_DIR = 'dados_cotacoes'
if not os.path.exists(OUT_DIR):
    os.makedirs(OUT_DIR)

DATA_FIM_DT = datetime.now()
DATA_INICIO_DT = DATA_FIM_DT - timedelta(days=30)
data_fim = DATA_FIM_DT.strftime('%m-%d-%Y')
data_inicio = DATA_INICIO_DT.strftime('%m-%d-%Y')

moedas = {
    'USD': 'Dólar Americano',
    'EUR': 'Euro',
    'GBP': 'Libra Esterlina',
    'JPY': 'Iene Japonês',
    'ARS': 'Peso Argentino'
}

dados_cotacoes = {}

def consulta_bcb(codigo, inicio_dt, fim_dt):
    inicio = inicio_dt.strftime('%m-%d-%Y')
    fim = fim_dt.strftime('%m-%d-%Y')
    url = (
        "https://olinda.bcb.gov.br/olinda/servico/PTAX/versao/v1/odata/"
        "CotacaoMoedaPeriodo(moeda=@moeda,dataInicial=@dataInicial,dataFinalCotacao=@dataFinalCotacao)"
        f"?@moeda='{codigo}'&@dataInicial='{inicio}'&@dataFinalCotacao='{fim}'&$top=1000&$format=json"
    )
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    return r.json()


for codigo, nome in moedas.items():
    print(f"Consultando {nome} ({codigo})...")
    try:
        dados = consulta_bcb(codigo, DATA_INICIO_DT, DATA_FIM_DT)
        valores = []
        if 'value' in dados and dados['value']:
            for item in dados['value']:
                valores.append({
                    'data': item['dataHoraCotacao'],
                    'cotacao_compra': item['cotacaoCompra'],
                    'cotacao_venda': item['cotacaoVenda']
                })
            if valores:
                df = pd.DataFrame(valores)
                df['data'] = pd.to_datetime(df['data'])
                df = df.sort_values('data').reset_index(drop=True)
                csv_path = os.path.join(OUT_DIR, f'cotacoes_{codigo}.csv')
                df.to_csv(csv_path, index=False)
                dados_cotacoes[codigo] = {'nome': nome, 'df': df}
                print(f" ✓ {len(df)} linhas salvas em {csv_path}")
        else:
            print(f" ✗ Nenhum dado retornado para {codigo}")
    except Exception as e:
        print(f" ✗ Erro consultando {codigo}: {e}")


def construir_df_corr(dados_dict):
    dfs = []
    for codigo, info in dados_dict.items():
        df = info['df'][['data', 'cotacao_venda']].copy()
        df = df.rename(columns={'cotacao_venda': f'{codigo}_venda'})
        dfs.append(df)
    if not dfs:
        return None

    df_merged = dfs[0]
    for df in dfs[1:]:
        df_merged = pd.merge(df_merged, df, on='data', how='outer')
    df_merged = df_merged.sort_values('data').reset_index(drop=True)
    df_merged = df_merged.fillna(method='ffill').dropna()  
    return df_merged

df_corr = construir_df_corr(dados_cotacoes)
if df_corr is not None and df_corr.shape[1] > 1:
    corr = df_corr.drop(columns=['data']).corr()
    corr.to_csv(os.path.join(OUT_DIR, 'correlacao_moedas.csv'))

    plt.figure(figsize=(8,6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1)
    plt.title('Correlação entre moedas (cotação de venda)')
    plt.tight_layout()
    heatmap_path = os.path.join(OUT_DIR, 'heatmap_correlacao.png')
    plt.savefig(heatmap_path, dpi=300)
    print(f" ✓ Correlação salva em 'correlacao_moedas.csv' e heatmap em '{heatmap_path}'")
else:
    print(" ✗ Não há dados suficientes para calcular correlação.")


if 'USD' in dados_cotacoes:
    df_usd = dados_cotacoes['USD']['df'].copy()

    df_usd = df_usd.reset_index(drop=True)
    df_usd['dias'] = (df_usd['data'] - df_usd['data'].iloc[0]).dt.total_seconds() / (3600*24)
    X = df_usd[['dias']].values.reshape(-1,1)
    y = df_usd['cotacao_venda'].values.reshape(-1,1)
    if len(X) >= 3:
        model = LinearRegression()
        model.fit(X, y)
        
        ultimo_dia = df_usd['dias'].iloc[-1]
        futuros_dias = np.array([ultimo_dia + i for i in range(1,6)]).reshape(-1,1)
        preds = model.predict(futuros_dias).flatten()
        df_pred = pd.DataFrame({
            'dias': futuros_dias.flatten(),
            'previsao_venda': preds
        })
        
        df_pred['data'] = df_usd['data'].iloc[0] + pd.to_timedelta(df_pred['dias'], unit='D')
        csv_previsao = os.path.join(OUT_DIR, 'previsao_usd_5dias.csv')
        df_pred[['data','previsao_venda']].to_csv(csv_previsao, index=False)
        
        plt.figure(figsize=(10,6))
        plt.plot(df_usd['data'], df_usd['cotacao_venda'], label='Histórico Venda (USD)')
        plt.plot(df_pred['data'], df_pred['previsao_venda'], marker='o', linestyle='--', label='Previsão 5 dias')
        plt.title('Previsão linear simples - USD (cotação venda)')
        plt.xlabel('Data')
        plt.ylabel('Valor R$')
        plt.legend()
        plt.tight_layout()
        path_previsao_png = os.path.join(OUT_DIR, 'previsao_usd_5dias.png')
        plt.savefig(path_previsao_png, dpi=300)
        print(f" ✓ Previsão USD salva em '{csv_previsao}' e gráfico em '{path_previsao_png}'")
    else:
        print(" ✗ Dados insuficientes para treinar o modelo de previsão (USD).")
else:
    print(" ✗ USD não presente nos dados; previsão não foi executada.")


try:
    
    ibov_ticker = '^BVSP'
    ibov = yf.download(ibov_ticker, start=DATA_INICIO_DT.strftime('%Y-%m-%d'), end=(DATA_FIM_DT + timedelta(days=1)).strftime('%Y-%m-%d'))
    if ibov.empty:
        ibov = yf.download('^BVSP', start=DATA_INICIO_DT.strftime('%Y-%m-%d'), end=(DATA_FIM_DT + timedelta(days=1)).strftime('%Y-%m-%d'))
    if not ibov.empty:
        ibov = ibov.reset_index()[['Date','Close']].rename(columns={'Date':'data','Close':'ibov_close'})
        ibov['data'] = pd.to_datetime(ibov['data'])
        ibov_path = os.path.join(OUT_DIR, 'ibovespa.csv')
        ibov.to_csv(ibov_path, index=False)
        print(f" ✓ Ibovespa salvo em '{ibov_path}'")
        
        if 'USD' in dados_cotacoes:
            usd_series = dados_cotacoes['USD']['df'][['data','cotacao_venda']].copy()
            merged = pd.merge_asof(usd_series.sort_values('data'), ibov.sort_values('data'), on='data', direction='nearest')
            merged = merged.dropna().reset_index(drop=True)
            
            merged['usd_norm'] = merged['cotacao_venda'] / merged['cotacao_venda'].iloc[0] * 100
            merged['ibov_norm'] = merged['ibov_close'] / merged['ibov_close'].iloc[0] * 100
            
            plt.figure(figsize=(10,6))
            plt.plot(merged['data'], merged['usd_norm'], label='USD (índice base 100)')
            plt.plot(merged['data'], merged['ibov_norm'], label='Ibovespa (índice base 100)')
            plt.title('Comparação USD vs Ibovespa (índice base 100)')
            plt.xlabel('Data')
            plt.ylabel('Índice (base 100)')
            plt.legend()
            plt.tight_layout()
            comp_path = os.path.join(OUT_DIR, 'comparacao_usd_ibov.png')
            plt.savefig(comp_path, dpi=300)
            print(f" ✓ Gráfico de comparação salvo em '{comp_path}'")
        else:
            print(" ✗ USD ausente, não foi possível comparar com Ibovespa.")
    else:
        print(" ✗ Falha ao obter dados do Ibovespa via yfinance.")
except Exception as e:
    print(f" ✗ Erro ao buscar Ibovespa: {e}")


figuras_plotly = {}

if df_corr is not None:
    df_long = df_corr.melt(id_vars=['data'], var_name='moeda', value_name='valor')
    fig_all = px.line(df_long, x='data', y='valor', color='moeda', title='Cotação de Moedas (venda) ao longo do tempo')
    figuras_plotly['todas_moedas'] = fig_all

if df_corr is not None:
    fig_corr = go.Figure(data=go.Heatmap(
        z=df_corr.drop(columns=['data']).corr().values,
        x=df_corr.drop(columns=['data']).columns,
        y=df_corr.drop(columns=['data']).columns,
        colorscale='RdBu',
        zmin=-1, zmax=1
    ))
    fig_corr.update_layout(title='Heatmap Correlação Moedas')
    figuras_plotly['heatmap'] = fig_corr

if 'USD' in dados_cotacoes and 'df_pred' in locals():
    fig_pred = go.Figure()
    fig_pred.add_trace(go.Scatter(x=df_usd['data'], y=df_usd['cotacao_venda'], mode='lines', name='Histórico USD'))
    fig_pred.add_trace(go.Scatter(x=df_pred['data'], y=df_pred['previsao_venda'], mode='markers+lines', name='Previsão 5 dias'))
    fig_pred.update_layout(title='Previsão USD (linear)')
    figuras_plotly['previsao_usd'] = fig_pred

try:
    if 'merged' in locals():
        fig_comp = px.line(merged, x='data', y=['usd_norm','ibov_norm'], labels={'value':'índice','variable':'série'}, title='USD vs Ibovespa (índice base 100)')
        figuras_plotly['comparacao'] = fig_comp
except Exception:
    pass


def start_dash(figs):
    if not DASH_AVAILABLE:
        print(" ✗ Dash não está instalado; para iniciar o dashboard instale 'dash' e rode de novo.")
        return

    app = dash.Dash(__name__)
    app.layout = html.Div([
        html.H1("Dashboard - Cotações e Análises"),
        dcc.Tabs([
            dcc.Tab(label='Todas as Moedas', children=[
                dcc.Graph(figure=figs.get('todas_moedas'))
            ]),
            dcc.Tab(label='Correlação', children=[
                dcc.Graph(figure=figs.get('heatmap'))
            ]),
            dcc.Tab(label='Previsão USD', children=[
                dcc.Graph(figure=figs.get('previsao_usd'))
            ]),
            dcc.Tab(label='Comparação USD/IBOV', children=[
                dcc.Graph(figure=figs.get('comparacao'))
            ])
        ])
    ])

    # Abrir automaticamente no navegador
    url = "http://127.0.0.1:8050"
    Timer(1, lambda: webbrowser.open(url)).start()
    
    print(f" ▶ Dashboard rodando em {url} (CTRL+C para parar)")
    app.run(debug=False)


LIMITE_ALERTA = 1.5  
SMTP_CONFIG = {
    'host': '',      
    'port': 587,
    'user': '',     
    'password': '', 
    'from_addr': '',
    'to_addrs': []   
}

def enviar_email_assunto_corpo(assunto, corpo, smtp_conf):
    if not smtp_conf.get('host') or not smtp_conf.get('user') or not smtp_conf.get('to_addrs'):
        print(" [ALERTA SIMULADO] ", assunto)
        print(corpo)
        return False
    try:
        msg = EmailMessage()
        msg['Subject'] = assunto
        msg['From'] = smtp_conf.get('from_addr') or smtp_conf['user']
        msg['To'] = ', '.join(smtp_conf['to_addrs'])
        msg.set_content(corpo)
        with smtplib.SMTP(smtp_conf['host'], smtp_conf.get('port', 587)) as smtp:
            smtp.starttls()
            smtp.login(smtp_conf['user'], smtp_conf['password'])
            smtp.send_message(msg)
        print(" ✓ Email enviado com sucesso.")
        return True
    except Exception as e:
        print(f" ✗ Falha ao enviar email: {e}")
        return False


for codigo, info in dados_cotacoes.items():
    df = info['df']
    if df.shape[0] >= 2:
        ult = df.iloc[-1]['cotacao_venda']
        penult = df.iloc[-2]['cotacao_venda']
        var_pct = (ult - penult) / penult * 100
        if abs(var_pct) >= LIMITE_ALERTA:
            assunto = f"[ALERTA] Variação de {codigo} = {var_pct:.2f}%"
            corpo = (f"A moeda {info['nome']} ({codigo}) variou {var_pct:.2f}% "
                    f"entre {df.iloc[-2]['data']} e {df.iloc[-1]['data']}.\n "
                    f"Última cotação (venda): {ult}\nPenúltima: {penult}")
            enviar_email_assunto_corpo(assunto, corpo, SMTP_CONFIG)


print("\n✅ Processo concluído. Arquivos salvos em:", OUT_DIR)
print(" Arquivos gerados:")
for f in os.listdir(OUT_DIR):
    print("  -", f)


if DASH_AVAILABLE and figuras_plotly:
    start_dash(figuras_plotly)
else:
    if not DASH_AVAILABLE:
        print("\n(Para dashboard interativo instale 'dash' e rode novamente.)")
