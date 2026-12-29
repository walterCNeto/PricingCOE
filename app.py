"""Pricing COE, aplicativo Streamlit. Execução com `streamlit run app.py`."""
from dataclasses import replace
import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from coe import *
from coe.casos import CASOS
from coe.custos import HEDGES
from coe.dados import historico, ler_simulador
from coe.estruturas import TIPOS_LIVRES
from coe.exposicao import perfil, valor_opcoes
from coe.hedge import delta_hedge
from coe.investidor import analisar
from coe.motor import CESTAS, simular

st.set_page_config(page_title="Pricing COE", page_icon="📐", layout="wide")
AZUL, LARANJA, VERDE, CINZA = "#257de0", "#f47230", "#00b894", "#666666"
CLASSES = {"acoes": "Ações e índices", "cambio": "Câmbio e ouro", "juros": "Juros e inflação", "outros": "Outros"}
num = lambda x, d=3: f"{x:,.{d}f}".replace(",", "@").replace(".", ",").replace("@", ".")
rot = lambda d: lambda x: d.get(x, x)
pct = lambda x, d=3: num(x, d) + "%"


def fig(titulo, x, y, altura=360, legenda=True):
    f = go.Figure()
    f.update_layout(title=dict(text=titulo, font=dict(size=15)), height=altura, margin=dict(l=10, r=10, t=70, b=10), hovermode="x unified",
                    separators=",.", plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", showlegend=legenda, font=dict(color="#191919"),
                    legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    f.update_xaxes(title=x, gridcolor="#e7e7e7", linecolor="#c2c2c2", zeroline=False); f.update_yaxes(title=y, gridcolor="#e7e7e7", linecolor="#c2c2c2", zeroline=False)
    return f


def linha(f, x, y, nome, cor, traco=None):
    f.add_trace(go.Scatter(x=x, y=y, name=nome, mode="lines", line=dict(color=cor, width=2, dash=traco), hovertemplate="%{y:.3f}"))


# ------------------------------------------------------------------ estado e predefinições
def _tab_ativos(lista):
    return pd.DataFrame([{"Ativo": a["nome"], "Classe": a["classe"], "Nível": a.get("nivel", 100.0), "Vol (%)": a["vol"], "Skew": a.get("skew", 0.0), "Convexidade": a.get("conv", 0.0),
                          "Renda ou cupom (%)": a["renda"], "Quanto": a.get("quanto", False), "Juro externo (%)": a.get("taxa_ext", 0.0),
                          "Corr. com câmbio": a.get("rho_fx", 0.0), "Vol câmbio (%)": a.get("vol_fx", 0.0)} for a in lista])


def carregar(nome):
    c, s = CASOS[nome], st.session_state
    e = CATALOGO[c["chave"]]
    s.update(grupo=e.grupo, chave=c["chave"], T=c["T"], cesta=c["cesta"], base="continua", di=c["di"], ftp=c["ftp"], corr0=c.get("corr", 0.0), usa_curva=False,
             ativos=_tab_ativos(c["ativos"]), ver=s.get("ver", 0) + 1, corr=None, nota=c["nota"], caso=nome, superficie=None)
    for p in e.params:
        s[f"p_{c['chave']}_{p.chave}"] = _tipo(p, c["params"].get(p.chave, p.padrao))
    s.pop("sol", None)


def _tipo(p, v): return p.opcoes[int(v >= .5)] if p.opcoes else float(v)


S = st.session_state


@st.cache_data(show_spinner="Lendo planilha")
def _ler(b): return ler_simulador(io.BytesIO(b))


if "ativos" not in S: carregar(next(iter(CASOS)))

st.title("Pricing COE")
st.caption("Precificação de certificados de operações estruturadas por decomposição em pernas. Valores em % do nominal.")

# ------------------------------------------------------------------ barra lateral
with st.sidebar:
    st.header("Ponto de partida")
    esc = st.selectbox("Caso do curso", list(CASOS), index=list(CASOS).index(S.caso))
    st.button("Carregar caso", on_click=carregar, args=(esc,), width="stretch")
    st.header("Estrutura")
    grupos = list(dict.fromkeys(e.grupo for e in CATALOGO.values()))
    st.selectbox("Família", grupos, key="grupo")
    ops = [k for k, e in CATALOGO.items() if e.grupo == S.grupo]
    if S.get("chave") not in ops: S.chave = ops[0]
    st.selectbox("Estrutura", ops, key="chave", format_func=lambda k: CATALOGO[k].nome)
    E = CATALOGO[S.chave]; st.caption(E.resumo)
    T = st.number_input("Prazo (anos)", .05, 30.0, step=.25, key="T", format="%.3f")
    kw = {}
    for p in E.params:
        ch = f"p_{S.chave}_{p.chave}"
        if ch not in S: S[ch] = _tipo(p, p.padrao)
        if p.opcoes: kw[p.chave] = p.opcoes.index(st.radio(p.rotulo, p.opcoes, key=ch, horizontal=True))
        else: kw[p.chave] = st.number_input(p.rotulo, float(p.minimo), float(p.maximo), step=float(p.passo), key=ch, help=p.ajuda or None, format="%.3f")
    st.header("Simulação")
    n = st.select_slider("Trajetórias", [10_000, 20_000, 40_000, 100_000, 200_000], 40_000)
    sem = st.number_input("Semente", 0, 10_000, 7)
    lv = st.toggle("Vol local quando houver smile", True)
    forca = st.toggle("Simular mesmo com fórmula fechada", False)
cfg = Config(n=n, semente=int(sem), vol_local=lv, forcar_mc=forca)

if S.chave == "payoff_livre":
    st.subheader("Payoff no vencimento")
    st.caption("Pontos (nível do ativo, pagamento além do capital protegido). Repita um nível para criar um salto.")
    t0 = pd.DataFrame([(0., 0.), (100., 0.), (130., 30.), (130., 10.), (200., 10.)], columns=["Nível", "Pagamento"])
    kw["pontos"] = tuple(map(tuple, st.data_editor(t0, num_rows="dynamic", key="ed_pts").dropna().to_numpy(float)))
if S.chave == "pernas_livres":
    st.subheader("Pernas")
    st.caption("Quantidade negativa indica opção vendida pelo investidor. Nas digitais, a quantidade é o pagamento em % do nominal.")
    t0 = pd.DataFrame([("Call", 1., 100., 0., "vencimento"), ("Call", -1., 127.5, 0., "vencimento")], columns=["Tipo", "Quantidade", "Strike", "Barreira", "Observação"])
    ed = st.data_editor(t0, num_rows="dynamic", key="ed_per", width="stretch", column_config={"Tipo": st.column_config.SelectboxColumn(options=TIPOS_LIVRES, required=True),
                        "Observação": st.column_config.SelectboxColumn(options=["vencimento", "continua"], required=True)}).dropna()
    kw["pernas"] = tuple(tuple(r) for r in ed.itertuples(index=False))

# ------------------------------------------------------------------ mercado
if S.get("nota") and S.chave == CASOS[S.caso]["chave"]: st.info(f"**{S.caso}.** {S.nota}")
with st.expander("Dados de mercado", expanded=True):
    c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1.4])
    base = c1.selectbox("Base das taxas", ["continua", "252"], key="base", format_func=rot({"continua": "Contínua (planilha do curso)", "252": "Exponencial 252 (DI)"}))
    di = c2.number_input("DI (% a.a.)", -5., 100., key="di", step=.1, format="%.4f"); ftp = c3.number_input("Captação, FTP (% a.a.)", -5., 100., key="ftp", step=.1, format="%.4f")
    cesta = c4.selectbox("Cesta", list(CESTAS), key="cesta", format_func=rot(CESTAS))
    cDI, cF = Curva.plana(di / 100, base), Curva.plana(ftp / 100, base)
    if st.toggle("Informar curvas por vértice", key="usa_curva"):
        cv = st.data_editor(pd.DataFrame({"Prazo (anos)": [.5, 1., 2., 5.], "DI (%)": [di] * 4, "Captação (%)": [ftp] * 4}), num_rows="dynamic", key="ed_cv").dropna()
        try: cDI, cF = (Curva.pontos(cv.iloc[:, 0], cv.iloc[:, i] / 100, base) for i in (1, 2))
        except ValueError as e: st.error(str(e)); st.stop()
    at = st.data_editor(S.ativos, num_rows="dynamic", key=f"ed_at{S.ver}", width="stretch", hide_index=True,
                        column_config={"Classe": st.column_config.SelectboxColumn(options=list(CLASSES), required=True),
                                       "Nível": st.column_config.NumberColumn(help="Nível corrente, com fixing inicial em 100"),
                                       "Skew": st.column_config.NumberColumn(help="Inclinação da vol em ln(K/F). Use valor negativo para índices, como -0,15"),
                                       "Convexidade": st.column_config.NumberColumn(help="Curvatura da vol em ln(K/F)²"),
                                       "Renda ou cupom (%)": st.column_config.NumberColumn(help="Dividendos, cupom cambial ou juro real"),
                                       "Corr. com câmbio": st.column_config.NumberColumn(help="Entre o ativo e o câmbio em reais por moeda estrangeira")}).dropna()
    if not len(at): st.warning("Inclua ao menos um ativo."); st.stop()
    at = at.reset_index(drop=True)
    corr = np.eye(len(at))
    if len(at) > 1 and cesta != "unico":
        r0 = np.full((len(at),) * 2, S.corr0); np.fill_diagonal(r0, 1.)
        st.caption("Correlação entre ativos (só o triângulo superior é lido)")
        M = st.data_editor(pd.DataFrame(r0, at["Ativo"], at["Ativo"]), key=f"ed_co{S.ver}_{len(at)}").to_numpy(float)
        corr = np.triu(M, 1); corr = corr + corr.T + np.eye(len(at))
    u1, u2 = st.columns(2)
    fx = u1.file_uploader("Superfície USD/BRL e curvas (Simulador_v22)", ["xlsm", "xlsx"], help="Lê a aba SupVol_Curvas e substitui DI, cupom e vol do primeiro ativo. A captação segue a informada acima.")
    hist = u2.file_uploader("Histórico de preços (CSV, uma coluna por ativo)", ["csv"], help="Estima vol e correlação históricas para conferência.")
    sup = None
    if fx:
        try: sup = _ler(fx.getvalue())
        except (ValueError, KeyError) as e: st.error(f"Arquivo não reconhecido. {e}")
        if sup: st.success("Curvas de DI e cupom e superfície de vol lidas da planilha, com data-base de 30/04/2018.")
    if hist:
        try:
            h = pd.read_csv(hist, sep=None, engine="python", decimal=","); h = h if h.dtypes.map(pd.api.types.is_numeric_dtype).any() else (hist.seek(0), pd.read_csv(hist, sep=None, engine="python"))[1]
            v, c = historico(h.select_dtypes("number")); a, b = st.columns(2)
            a.dataframe((v * 100).rename("Vol histórica (%)").to_frame().style.format("{:.3f}")); b.dataframe(c.style.format("{:.3f}"))
        except Exception as e: st.error(f"Não foi possível ler o histórico. {e}")

try:
    AT = []
    for i, r in at.iterrows():
        q = dict(taxa_ext=Curva.plana(r["Juro externo (%)"] / 100), rho_fx=float(r["Corr. com câmbio"]), vol_fx=r["Vol câmbio (%)"] / 100) if r["Quanto"] else {}
        vol, renda = Volatilidade.plana(r["Vol (%)"] / 100, r["Skew"], r["Convexidade"]), Curva.plana(r["Renda ou cupom (%)"] / 100, "continua")
        if sup and i == 0: vol, renda = sup[2], sup[1]
        if r["Vol (%)"] <= 0 or r["Nível"] <= 0: raise ValueError(f"Vol e nível de {r['Ativo']} precisam ser positivos.")
        AT.append(Ativo(str(r["Ativo"]), vol, renda, r["Classe"], spot=float(r["Nível"]), **q))
    if sup: cDI = sup[0]
    if S.chave == "cdi_digital":        # o subjacente é o próprio CDI
        sig = st.number_input("Vol absoluta da taxa curta (p.p. por raiz de ano)", .01, 10., 1.5, .1); rev = st.number_input("Reversão à média", 0., 5., .1, .05)
        AT, corr, cesta = [ativo_cdi(sig / 100, T, rev)], np.eye(1), "unico"
    m = Mercado(cDI, cF, AT if cesta != "unico" else AT[:1], corr if cesta != "unico" else ())
    ruins = [a.nome for a in m.ativos if a.vol.tem_smile and a.vol.arbitragem([T / 4, T / 2, T])]
    if ruins: st.warning(f"O smile informado gera arbitragem estática no prazo do COE em {', '.join(ruins)}. Reduza skew ou convexidade antes de usar o preço.")
    coe = montar(S.chave, T, cesta, **kw); pr = precificar(coe, m, cfg)
except (ValueError, np.linalg.LinAlgError) as e:
    st.error(f"Não foi possível precificar. {e}"); st.stop()

# ------------------------------------------------------------------ custos
with st.expander("Custos, capital e margem"):
    a, b, c = st.columns(3)
    dist = a.number_input("Distribuição (% flat)", 0., 50., 1., .1); oper = a.number_input("Operacional (% flat)", 0., 50., .2, .05); outros = a.number_input("Impostos e outros (% a.a.)", 0., 20., 0., .05)
    hd = b.selectbox("Hedge", list(HEDGES), format_func=rot(HEDGES)); bo = b.number_input("Bid-offer de vol (p.p.)", 0., 20., .5, .1); cap = b.number_input("Custo de capital (% a.a.)", 0., 100., 10., .5)
    sp = c.number_input("CDS da contraparte (% a.a.)", 0., 50., 1., .1); fpr = c.selectbox("FPR da contraparte", [.5, .85, 1.0], format_func=lambda x: f"{x:.0%}"); fc = c.selectbox("Aplicação do caixa", [0., .5], format_func=rot({0.: "Tesouro ou BC (FPR 0%)", .5: "IF parceira (FPR 50%)"}))
    xt = {}
    if hd == "back_to_back": xt = dict(fva_captacao=c.number_input("FVA, captação menos livre de risco (% a.a.)", 0., 20., 0., .1) / 100)
    else:
        xt = dict(capital_mercado=b.number_input("Capital de mercado (% da exposição)", 0., 100., 8., .5) / 100, negociacao=c.number_input("Custo por giro do hedge (%)", 0., 5., .05, .01) / 100, giros_ano=c.number_input("Giros da exposição por ano", 0., 250., 12., 1.))
cust = Custos(dist, oper, outros, hd, bo, custo_capital=cap / 100, fpr_contraparte=fpr, fpr_caixa=fc, spread_contraparte=sp / 100, **xt)
classe = m.ativos[0].classe


def vega_total(k):
    if not bo: return 0.0
    f = lambda d: precificar(k, m.mapear(lambda a: replace(a, vol=a.vol.deslocar(d))), cfg).valor
    return f(.005) - f(-.005)


def exposicao_delta(k):
    if hd == "back_to_back": return 0.0
    f = lambda d: precificar(k, m.mapear(lambda a: replace(a, spot=a.spot * d)), cfg).opcoes
    return abs(f(1.01) - f(.99)) / 2





def resultado(k, p, completo=False):
    ex = perfil(k, m) if completo and hd == "back_to_back" else None
    cc = replace(cust, exposicao_delta=exposicao_delta(k)) if hd != "back_to_back" else cust
    return apurar(p, m, T, cc, vega_total(k), classe, (ex["EPE"], ex["ENE"]) if ex else None), ex


res, exp_ = resultado(coe, pr, True)

abas = st.tabs(["Preço", "Payoff", "Riscos", "MtM e recompra", "Investidor", "Hedge e contraparte", "Metodologia"])
# ------------------------------------------------------------------ preço
with abas[0]:
    k = st.columns(5)
    k[0].metric("Caixa", pct(pr.caixa)); k[1].metric("Opções", pct(pr.opcoes)); k[2].metric("Valor justo", pct(pr.valor), help=f"Erro padrão da simulação de {num(pr.erro)} p.p." if pr.erro else "Fórmula fechada")
    k[3].metric("Margem bruta", pct(res["margem_bruta"])); k[4].metric("Margem líquida", pct(res["margem"]), f"{num(res['margem_aa'])}% a.a.", delta_color="off", delta_arrow="off")
    if res["margem"] < 0: st.warning("A margem líquida está negativa. A 100% do nominal, o emissor perderia dinheiro com esses termos.")
    a, b = st.columns([1.5, 1])
    d = pd.DataFrame(pr.linhas)[["componente", "qtd", "unitario", "valor", "erro", "metodo"]]
    d.loc[len(d)] = ["Valor justo", np.nan, np.nan, pr.valor, pr.erro, ""]
    d.columns = ["Componente", "Quantidade", "Preço unitário", "Valor (% nominal)", "Erro padrão", "Método"]
    for c in d.columns[1:5]: d[c] = [("" if pd.isna(v) else num(v)) for v in d[c]]
    a.markdown("**Decomposição**"); a.dataframe(d.style.set_properties(subset=list(d.columns[1:5]), **{"text-align": "right"}), hide_index=True, width="stretch")
    q = pd.DataFrame([*res["custos"].items(), ("Total de custos", res["total"])], columns=["Custo", "% nominal"])
    b.markdown("**Custos**"); b.dataframe(q.style.format({"% nominal": num}), hide_index=True, width="stretch")
    st.caption(f"Modalidade. {coe.modalidade}. Capital alocado de {num(res['capital'])}% do nominal.")
    st.markdown("**Encontrar o parâmetro que entrega a margem desejada**")
    rs = sorted((p for p in E.params if p.chave in E.resolve), key=lambda p: E.resolve.index(p.chave))
    x, y, z = st.columns([2, 1.3, 1], vertical_alignment="bottom")
    pq = x.selectbox("Parâmetro", rs, format_func=lambda p: p.rotulo); alvo = y.number_input("Margem líquida alvo (%)", -50., 100., 1., .1)
    if z.button("Resolver", width="stretch"):
        try:
            with st.spinner("Resolvendo"): S.sol = (S.chave, pq.chave, pq.rotulo, resolver(S.chave, T, alvo, pq.chave, m, replace(cfg, n=min(n, 20_000)), lambda k_, p_: resultado(k_, p_)[0]["margem"], cesta, **kw), alvo)
        except ValueError as e: S.pop("sol", None); st.error(str(e))
    if S.get("sol") and S.sol[0] == S.chave:
        s_ = S.sol
        def aplicar(): S[f"p_{s_[0]}_{s_[1]}"] = float(s_[3]); S.pop("sol", None)
        st.success(f"{s_[2]} igual a {num(s_[3])} para margem líquida de {pct(s_[4])}."); st.button("Aplicar à estrutura", on_click=aplicar)

# ------------------------------------------------------------------ payoff
europeia = cesta == "unico" and valor_opcoes(coe, m, T, np.array([100.])) is not None and not any(p.continua or len(p.datas()) > 1 for p in coe.pernas)
with abas[1]:
    f = fig("Payoff no vencimento", "Nível do ativo (fixing inicial = 100)" if cesta == "unico" else f"{CESTAS[cesta]}, nível final", "Recebido (% do nominal)", 440)
    if europeia:
        cx = sum(p.qtd * (p.valor if isinstance(p, Caixa) else 100 + p.retorno if isinstance(p, RiscoCredito) else sum(v for _, v in p.pagamentos)) for p in coe.pernas if p.conta == "caixa")
        g = np.unique(np.r_[np.linspace(1, 250, 2491), [w + e for p in coe.pernas for w in [getattr(p, "K", 100), getattr(p, "H", 100)] for e in (-1e-6, 1e-6)]]); g = g[g > 0]
        linha(f, g, cx + valor_opcoes(coe, m, T, g), "COE no vencimento", AZUL); linha(f, g, g, "Ativo", CINZA, "dot")
        if S.chave == "credito": st.caption("Cenário sem evento de crédito.")
    else:
        tr = simular(coe, m, replace(cfg, n=2000)); tot = sum(p.qtd * x for p in coe.pernas for _, x, _ in p.fluxos(tr)); fim = tr.em(max(tr.tempos))
        f.add_trace(go.Scatter(x=fim, y=tot, mode="markers", name="Trajetórias simuladas", marker=dict(color=AZUL, size=8, opacity=.35), hovertemplate="nível %{x:.3f}<br>recebido %{y:.3f}")); f.update_layout(hovermode="closest", showlegend=False)
        st.caption("O pagamento depende da trajetória, então cada ponto é uma trajetória simulada (2.000 no total, medida neutra ao risco).")
    st.plotly_chart(f, width="stretch")
    if not europeia and any(isinstance(p, Autocall) for p in coe.pernas):
        fl = [(t, x) for p in coe.pernas for t, x, c in p.fluxos(tr) if c == "caixa"]
        st.dataframe(pd.DataFrame({"Data (anos)": [t for t, _ in fl], "Probabilidade de encerrar (%)": [100 * np.mean(x > 0) for _, x in fl]}).style.format(num), hide_index=True)

# ------------------------------------------------------------------ riscos
with abas[2]:
    st.caption("Variação do valor justo da nota em p.p. do nominal. Para o emissor, que está vendido na nota, o sinal se inverte.")
    s = pd.DataFrame(sensibilidades(coe, m, cfg), columns=["Sensibilidade", "p.p. do nominal"])
    nom = st.number_input("Nominal da emissão (R$ milhões)", .1, 1e5, 50., 10.); s["R$ mil"] = s.iloc[:, 1] * nom * 10
    st.dataframe(s.style.format({"p.p. do nominal": lambda v: num(v, 5), "R$ mil": num}), hide_index=True, width="stretch")
    st.markdown("**Cenário de estresse**")
    e = st.columns(4); ds = e[0].number_input("Ativo (%)", -99., 300., -30., 5.); dv = e[1].number_input("Vol (p.p.)", -50., 100., 10., 1.); dr = e[2].number_input("DI e captação (p.p.)", -20., 50., 3., .5); dc = e[3].number_input("Spread de captação (p.p.)", -10., 50., 1., .5)
    ms = m.com(di=m.di.deslocar(dr / 100), captacao=m.captacao.deslocar((dr + dc) / 100)).mapear(lambda a: replace(a, spot=a.spot * (1 + ds / 100), vol=a.vol.deslocar(dv / 100)))
    vs = precificar(coe, ms, cfg); st.write(f"Valor no estresse de **{pct(vs.valor)}**, variação de **{num(vs.valor - pr.valor)} p.p.** ({num(vs.caixa - pr.caixa)} no caixa e {num(vs.opcoes - pr.opcoes)} nas opções).")

# ------------------------------------------------------------------ MtM
with abas[3]:
    a, b = st.columns(2); desc = a.number_input("Desconto na recompra (% do MtM)", 0., 50., 1., .1); fr = b.multiselect("Fração do prazo decorrida (%)", [5, 10, 25, 50, 75, 90, 95], [25, 50, 75], max_selections=3)
    if fr:
        fr = sorted(fr); g = np.linspace(50, 160, 23) if europeia or not coe.nec_simulacao(m) else np.linspace(50, 160, 12)
        G = mtm_grade(coe, m, [T * x / 100 for x in fr], g, replace(cfg, n=10_000)); f = fig("Valor da nota antes do vencimento", "Nível do ativo", "MtM (% do nominal)", 420)
        for i, x in enumerate(fr): linha(f, g, G[i], f"{num(T * x / 100, 2)} anos", (AZUL, LARANJA, VERDE)[i])
        f.add_hline(y=100, line=dict(color="#c2c2c2", width=1)); st.plotly_chart(f, width="stretch")
        t = pd.DataFrame(G.T * (1 - desc / 100), columns=[f"{num(T * x / 100, 2)} anos" for x in fr]); t.insert(0, "Nível", g)
        st.markdown("**Valor de recompra**"); st.dataframe(t.style.format(num), hide_index=True, width="stretch")
        st.caption("Curvas e vols mantidas por prazo. Em estruturas com trajetória, supõe barreira não tocada, nenhum resgate anterior e histórico log-linear até o nível corrente.")

# ------------------------------------------------------------------ investidor
with abas[4]:
    a, b = st.columns(2)
    pad = float(np.mean([(m.di.z(T) if not x.quanto else x.taxa_ext.z(T)) - x.renda.z(T) for x in m.ativos]) * 100)
    mu = a.number_input("Retorno esperado do ativo (% a.a., contínuo, sem renda)", -50., 100., round(pad, 3), .5, help="O padrão é o forward, isto é, sem prêmio de risco.", disabled=S.chave == "cdi_digital"); pc = b.number_input("Referência (% do CDI)", 1., 200., 100., 5.)
    try: iv = analisar(coe, m, mu / 100, cfg, pc / 100)
    except ValueError as e: st.error(str(e)); st.stop()
    k = st.columns(4); k[0].metric("Probabilidade de superar o CDI", pct(100 * iv["p_supera_cdi"])); k[1].metric("Probabilidade de receber só o principal", pct(100 * iv["p_so_principal"]))
    k[2].metric("Probabilidade de perda nominal", pct(100 * iv["p_perda"])); k[3].metric("CDI líquido", f"{pct(100 * iv['cdi_aa'])} a.a.")
    f = fig("Distribuição da rentabilidade líquida", "Rentabilidade líquida (% a.a.)", "Trajetórias (%)", 380, False); r = np.clip(100 * iv["aa"], -60, None)
    f.add_trace(go.Histogram(x=r, nbinsx=50, histnorm="percent", marker=dict(color=AZUL, line=dict(color="#ffffff", width=2)), hovertemplate="%{y:.3f}%<extra></extra>"))
    f.add_vline(x=100 * iv["cdi_aa"], line=dict(color=LARANJA, width=2), annotation_text="CDI líquido", annotation_font_color="#191919"); st.plotly_chart(f, width="stretch")
    st.dataframe(pd.DataFrame({"Quantil": [f"{q:.0%}" for q in iv["quantis"]], "Rentabilidade líquida (% a.a.)": [100 * v for v in iv["quantis"].values()]}).style.format({"Rentabilidade líquida (% a.a.)": num}), hide_index=True)
    st.caption("IR pela tabela regressiva da renda fixa. Fluxos antecipados são reinvestidos no CDI líquido até o prazo final. Não considera o risco de crédito do emissor nem é recomendação de investimento.")

# ------------------------------------------------------------------ hedge
with abas[5]:
    st.markdown("**Delta hedge com vol realizada diferente da implícita**")
    if any(valor_opcoes(coe, m, x, np.array([m.ativos[0].spot])) is None for x in (0., T / 2)): st.info("Disponível para estruturas de ativo único com fórmula fechada.")
    else:
        a, b, c = st.columns(3); vi = float(m.ativos[0].vol.atm_t(T)) * 100
        vr = a.number_input("Vol realizada (%)", .1, 300., round(vi, 3), 1.); it = b.number_input("Rebalanceamento (dias úteis)", 1, 63, 1); ct = c.number_input("Custo de negociação (% do volume)", 0., 5., .02, .01)
        if st.toggle("Simular o hedge", False):
            h = delta_hedge(coe, m, vr / 100, None, int(it), ct / 100); x = h["pnl"]; k = st.columns(4)
            k[0].metric("Prêmio das opções", pct(h["premio"])); k[1].metric("P&L médio", pct(x.mean())); k[2].metric("Desvio-padrão", pct(x.std())); k[3].metric("VaR 99%", pct(-np.quantile(x, .01)))
            f = fig("P&L do emissor no hedge, a valor presente", "P&L (% do nominal)", "Trajetórias (%)", 340, False); f.add_trace(go.Histogram(x=x, nbinsx=50, histnorm="percent", marker=dict(color=AZUL, line=dict(color="#ffffff", width=2)), hovertemplate="%{y:.3f}%<extra></extra>")); st.plotly_chart(f, width="stretch")
    st.markdown("**Exposição à contraparte do hedge**")
    ex = exp_ or perfil(coe, m)
    if ex is None: st.info("Sem fórmula fechada, o CVA usa o prêmio como EPE descontada, resultado exato quando o pacote de opções nunca fica negativo.")
    else:
        f = fig("Exposição da opção comprada no hedge", "Tempo (anos)", "% do nominal", 340); linha(f, ex["t"], ex["EE"], "EE descontada", AZUL); linha(f, ex["t"], ex["PFE"], "PFE 95%", LARANJA); linha(f, ex["t"], ex["NEE"], "NEE descontada", VERDE); st.plotly_chart(f, width="stretch")
        st.write(f"EPE descontada de {pct(ex['EPE'])} e ENE descontada de {pct(ex['ENE'])}.")

with abas[6]:
    st.markdown(open(__file__.replace("app.py", "METODOLOGIA.md"), encoding="utf-8").read())
