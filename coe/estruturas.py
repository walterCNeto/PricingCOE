"""Catálogo de estruturas do curso e das lâminas, com seus parâmetros editáveis.

Cada item gera um COE a partir de pernas elementares. Uma estrutura nova entra
no aplicativo inteiro ao ser registrada aqui.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq
from .motor import COE, precificar
from .pernas import *

PROT, RISCO, CRED = "Valor nominal protegido", "Valor nominal em risco", "Risco de crédito"


@dataclass(frozen=True)
class P:
    chave: str; rotulo: str; padrao: float; minimo: float; maximo: float; passo: float = 1.0; ajuda: str = ""; opcoes: tuple = ()   # rótulos de 0 e 1


@dataclass(frozen=True)
class Estrutura:
    nome: str; grupo: str; resumo: str; params: tuple; fabrica: object; resolve: tuple = (); cesta: bool = True


CATALOGO: dict[str, Estrutura] = {}


def _reg(chave, nome, grupo, resumo, params, resolve=(), cesta=True):
    def deco(fn):
        CATALOGO[chave] = Estrutura(nome, grupo, resumo, tuple(params), fn, tuple(resolve), cesta); return fn
    return deco


def _datas(T, por_ano): 
    n = max(1, int(round(T * por_ano))); return tuple(float(x) for x in np.linspace(T / n, T, n))


part = lambda v=100., r="Participação na alta (%)": P("part", r, v, 0, 5000, 5)
piso = lambda v=100.: P("piso", "Capital protegido (% do nominal)", v, 0, 150, 1, "Acima de 100 há rentabilidade mínima.")


@_reg("capital_protegido", "Capital protegido (call)", "Capital protegido", "Caixa mais call. Participa da alta acima do strike.",
      [piso(), part(), P("k", "Strike (%)", 100, 1, 300)], ("part", "k", "piso"))
def _(T, piso, part, k): return [Caixa("Caixa bullet", 1, T, piso), Vanilla("Call", part / 100, "C", k, T)], PROT if piso >= 100 else RISCO


@_reg("call_spread", "Alta com teto (call spread)", "Capital protegido", "Participa da alta até o limitador, como o COE de Ibovespa do Bradesco.",
      [piso(), part(), P("k", "Strike (%)", 100, 1, 300), P("teto", "Teto de alta (%)", 27.5, .1, 500, .5)], ("part", "teto", "piso"))
def _(T, piso, part, k, teto):
    return [Caixa("Caixa bullet", 1, T, piso), Vanilla("Call comprada", part / 100, "C", k, T),
            Vanilla("Call vendida", -part / 100, "C", k + teto, T)], PROT if piso >= 100 else RISCO


@_reg("baixa_teto", "Baixa com teto (put spread)", "Capital protegido", "Participa da queda até o limitador.",
      [piso(), part(100., "Participação na baixa (%)"), P("k", "Strike (%)", 100, 1, 300), P("teto", "Teto de queda (%)", 20, .1, 99, .5)], ("part", "teto"))
def _(T, piso, part, k, teto):
    return [Caixa("Caixa bullet", 1, T, piso), Vanilla("Put comprada", part / 100, "P", k, T),
            Vanilla("Put vendida", -part / 100, "P", max(k - teto, .01), T)], PROT if piso >= 100 else RISCO


@_reg("digital", "Digital", "Capital protegido", "Cupom fixo se o ativo terminar do lado combinado da barreira.",
      [piso(), P("cupom", "Cupom no período (%)", 23, 0, 500, .5), P("k", "Barreira (%)", 100, 1, 300, .5), P("alta", "Direção", 1, 0, 1, opcoes=("Baixa", "Alta"))],
      ("cupom", "k"))
def _(T, piso, cupom, k, alta):
    return [Caixa("Caixa bullet", 1, T, piso), Digital("Call digital" if alta >= .5 else "Put digital", cupom, "C" if alta >= .5 else "P", k, T)], PROT if piso >= 100 else RISCO


@_reg("straddle_ko", "Straddle com knock-out", "Capital protegido", "Paga a variação em módulo entre duas barreiras, como o COE de dólar do Citi.",
      [piso(), part(125., "Participação (%)"), P("k", "Strike (%)", 100, 1, 300), P("hs", "Barreira superior (%)", 122.5, 1, 500, .5),
       P("hi", "Barreira inferior (%)", 87, 0.1, 300, .5), P("cont", "Observação da barreira", 0, 0, 1, opcoes=("Vencimento", "Contínua"))], ("part", "hs"))
def _(T, piso, part, k, hs, hi, cont):
    o, a, b = ("continua", hi, hs) if cont >= .5 else ("vencimento", None, None)
    return [Caixa("Caixa bullet", 1, T, piso), Barreira("Call knock-out", part / 100, "C", k, hs, T, "out", "up", o, a),
            Barreira("Put knock-out", part / 100, "P", k, hi, T, "out", "down", o, b)], PROT if piso >= 100 else RISCO


@_reg("cliquet", "Cliquet", "Capital protegido", "Soma de retornos periódicos com limites locais e globais.",
      [piso(), P("n", "Subperíodos", 10, 1, 120), P("pl", "Piso local (%)", -10, -100, 0, .5), P("tl", "Teto local (%)", 10, 0, 100, .5),
       P("pg", "Rentabilidade mínima (%)", 5, -100, 200, .5), P("tg", "Rentabilidade máxima (%)", 100, 0, 1000, 5)], ("tl", "pg"))
def _(T, piso, n, pl, tl, pg, tg):
    return [Caixa("Caixa bullet", 1, T, piso), Cliquet("Opção cliquet", 1, _datas(T, n / T), pl, tl, pg, tg)], PROT if piso + pg >= 100 else RISCO


@_reg("asiatico", "Alta média (asiática)", "Capital protegido", "Call sobre a média das observações.",
      [piso(), part(), P("k", "Strike (%)", 100, 1, 300), P("freq", "Observações por ano", 12, 1, 252)], ("part", "k"))
def _(T, piso, part, k, freq):
    return [Caixa("Caixa bullet", 1, T, piso), Asiatica("Call asiática", part / 100, "C", k, _datas(T, freq))], PROT if piso >= 100 else RISCO


@_reg("ipca_max", "IPCA Max (maior entre dois)", "Juros e inflação", "Maior entre uma taxa prefixada e um múltiplo da variação do índice.",
      [P("fixo", "Rentabilidade mínima no período (%)", 14, 0, 1000, .1), part(120., "Percentual do IPCA (%)")], ("part", "fixo"), cesta=False)
def _(T, fixo, part):
    return [Caixa("Caixa com taxa mínima", 1, T, 100 + fixo),
            Vanilla("Call sobre o IPCA", part / 100, "C", 100 + (fixo / (part / 100) if part > 0 else 1e6), T)], PROT


@_reg("cdi_digital", "Digital de CDI (pré condicionada)", "Juros e inflação", "Taxa alta se o CDI acumulado ficar abaixo do gatilho.",
      [P("gat", "Gatilho do CDI (% a.a.)", 14, .01, 60, .01), P("alta", "Taxa se ficar abaixo (% a.a.)", 20, 0, 100, .1),
       P("baixa", "Taxa se ficar acima (% a.a.)", 0, 0, 100, .1)], ("alta", "gat", "baixa"), cesta=False)
def _(T, gat, alta, baixa):
    fv = lambda x: 100 * (1 + x / 100) ** T
    return [Caixa("Caixa com taxa mínima", 1, T, fv(baixa)), Digital("Put digital sobre o CDI", fv(alta) - fv(baixa), "P", fv(gat), T)], PROT


ki = lambda v=50.: P("ki", "Barreira de knock-in (%)", v, 1, 100, .5)
kc = lambda v=1: P("cont", "Observação da barreira", v, 0, 1, opcoes=("Vencimento", "Contínua"))
_o = lambda c: "continua" if c >= .5 else "vencimento"
_put = lambda T, ki, cont: Barreira("Put knock-in vendida", -1, "P", 100, ki, T, "in", "down", _o(cont))


@_reg("reverse", "Reverse convertible", "Capital em risco", "Cupons altos com put knock-in vendida pelo investidor.",
      [P("cupom", "Cupom (% a.a.)", 6.5, 0, 100, .1), P("freq", "Pagamentos por ano", 1, 1, 12), ki(), kc()], ("cupom", "ki"))
def _(T, cupom, freq, ki, cont):
    d = _datas(T, freq)
    return [Caixa("Caixa bullet", 1, T, 100), CuponsFixos("Fluxo de cupons", cupom, tuple((t, T / len(d)) for t in d)), _put(T, ki, cont)], RISCO


@_reg("tracker", "Accelerated tracker", "Capital em risco", "Alta multiplicada até um teto, com put knock-in vendida.",
      [part(500.), P("teto", "Nível do teto (%)", 116.5, 100.1, 500, .5), ki(), kc()], ("part", "teto", "ki"))
def _(T, part, teto, ki, cont):
    return [Caixa("Caixa bullet", 1, T, 100), Vanilla("Call comprada", part / 100, "C", 100, T), Vanilla("Call vendida", -part / 100, "C", teto, T), _put(T, ki, cont)], RISCO


@_reg("bull_bear", "Bull-bear", "Capital em risco", "Ganha na alta e na baixa moderada, com perda abaixo da barreira.",
      [P("pa", "Participação na alta (%)", 200, 0, 1000, 5), P("ta", "Nível do teto na alta (%)", 150, 100.1, 500), P("pb", "Participação na baixa (%)", 150, 0, 1000, 5),
       P("tb", "Nível do teto na baixa (%)", 70, .1, 99.9), ki(55.), kc(0)], ("pa", "pb", "ta"))
def _(T, pa, ta, pb, tb, ki, cont):
    return [Caixa("Caixa bullet", 1, T, 100), Vanilla("Call comprada", pa / 100, "C", 100, T), Vanilla("Call vendida", -pa / 100, "C", ta, T),
            Vanilla("Put comprada", pb / 100, "P", 100, T), Vanilla("Put vendida", -pb / 100, "P", tb, T), _put(T, ki, cont)], RISCO


@_reg("growth", "Growth certificate", "Capital em risco", "Retorno fixo se o ativo não cair além da barreira.",
      [P("cupom", "Retorno fixo (%)", 43, 0, 500, .5), ki(60.), kc(0)], ("cupom", "ki"))
def _(T, cupom, ki, cont): return [Caixa("Caixa bullet", 1, T, 100), Digital("Call digital", cupom, "C", ki, T), _put(T, ki, cont)], RISCO


@_reg("range_accrual", "Range accrual", "Capital em risco", "Taxa acumulada pelas observações dentro do intervalo.",
      [P("cupom", "Taxa (% a.a.)", 7.4, 0, 100, .1), P("inf", "Limite inferior (%)", 60, .1, 300), P("sup", "Limite superior (%)", 1000, 1, 1000), P("freq", "Observações por ano", 12, 1, 252),
       P("prot", "Principal", 0, 0, 1, opcoes=("Em risco", "Protegido")), ki(), kc()], ("cupom", "inf"))
def _(T, cupom, inf, sup, freq, prot, ki, cont):
    l = [Caixa("Caixa bullet", 1, T, 100), RangeAccrual("Fluxo range", cupom * T, inf, sup if sup < 1000 else 1e9, _datas(T, freq))]
    return (l, PROT) if prot >= .5 else (l + [_put(T, ki, cont)], RISCO)


@_reg("autocall", "Autocall / kick-out", "Resgate antecipado", "Encerra na primeira data em que o ativo supera o gatilho e paga o cupom acumulado.",
      [P("cupom", "Cupom por observação (%)", 10.5, 0, 100, .1), P("freq", "Observações por ano", 2, 1, 12), P("gat", "Gatilho (%)", 100, 1, 300, .5),
       P("degrau", "Redução do gatilho por observação (p.p.)", 0, 0, 20, .5), P("prot", "Principal", 1, 0, 1, opcoes=("Em risco", "Protegido")), ki(), kc()], ("cupom", "gat", "ki"))
def _(T, cupom, freq, gat, degrau, prot, ki, cont):
    d = _datas(T, freq); j = np.arange(len(d))
    return [Autocall("Autocall", 1, d, tuple(gat - degrau * j), tuple(cupom * (j + 1)), 0, 0, True, prot >= .5, ki, _o(cont))], PROT if prot >= .5 else RISCO


@_reg("phoenix", "Phoenix (cupom condicional)", "Resgate antecipado", "Cupom periódico se o ativo estiver acima da barreira, com ou sem memória.",
      [P("cupom", "Cupom por observação (%)", 5, 0, 100, .1), P("freq", "Observações por ano", 2, 1, 12), P("gat", "Gatilho de resgate (%)", 100, 1, 300, .5), P("bc", "Barreira do cupom (%)", 70, 1, 300, .5),
       P("mem", "Memória do cupom", 1, 0, 1, opcoes=("Sem memória", "Com memória")), P("prot", "Principal", 0, 0, 1, opcoes=("Em risco", "Protegido")), ki(60.), kc(0)], ("cupom", "bc", "ki"))
def _(T, cupom, freq, gat, bc, mem, prot, ki, cont):
    d = _datas(T, freq); n = len(d)
    return [Autocall("Phoenix", 1, d, (gat,) * n, (0.,) * n, cupom, bc, mem >= .5, prot >= .5, ki, _o(cont))], PROT if prot >= .5 else RISCO


@_reg("credito", "COE de crédito (CLN)", "Crédito", "Taxa de proteção enquanto a entidade de referência não tiver evento de crédito.",
      [P("taxa", "Taxa da nota (% a.a.)", 15, 0, 100, .1), P("cds", "Spread de crédito da referência (% a.a.)", 2, 0, 50, .1), P("rec", "Recuperação (%)", 40, 0, 95)], ("taxa",), cesta=False)
def _(T, taxa, cds, rec):
    return [RiscoCredito("Nota referenciada em crédito", 1, T, cds / 100 / (1 - rec / 100), rec / 100, 100 * ((1 + taxa / 100) ** T - 1))], CRED


@_reg("payoff_livre", "Payoff livre (tabela de pontos)", "Sob medida", "Qualquer payoff no vencimento desenhado por pontos, com saltos.",
      [piso(), P("esc", "Escala do payoff (%)", 100, 0, 5000, 5)], ("esc", "piso"))
def _(T, piso, esc, pontos=((0, 0), (100, 0), (130, 30), (130, 10), (200, 10))):
    return [Caixa("Caixa bullet", 1, T, piso), TabelaPayoff("Payoff livre", esc / 100, tuple(map(tuple, pontos)), T)], PROT if piso >= 100 else RISCO


TIPOS_LIVRES = ("Call", "Put", "Call digital", "Put digital", "Call knock-out alta", "Put knock-out baixa", "Call knock-in alta", "Put knock-in baixa")


@_reg("pernas_livres", "Pernas livres", "Sob medida", "Monta a estrutura perna a perna, como na aba Calculadora da planilha do curso.", [piso()], ("piso",))
def _(T, piso, pernas=(("Call", 1.0, 100.0, 0.0, "vencimento"),)):
    l = [Caixa("Caixa bullet", 1, T, piso)]
    for tipo, q, k, h, obs in pernas:
        cp = "C" if tipo.startswith("Call") else "P"
        if "digital" in tipo: l.append(Digital(tipo, q, cp, k, T))
        elif "knock" in tipo: l.append(Barreira(tipo, q, cp, k, h, T, "out" if "out" in tipo else "in", "up" if cp == "C" else "down", obs))
        else: l.append(Vanilla(tipo, q, cp, k, T))
    return l, "Conforme as pernas"


def montar(chave, T, cesta="unico", **kw):
    e = CATALOGO[chave]
    desconhecidos = set(kw) - {p.chave for p in e.params} - {"pontos", "pernas"}
    if desconhecidos:
        raise ValueError(f"Parâmetros desconhecidos em {chave}, {sorted(desconhecidos)}")
    pernas, mod = e.fabrica(T, **({p.chave: p.padrao for p in e.params} | kw))
    return COE(e.nome, T, pernas, cesta, mod)


def resolver(chave, T, alvo, parametro, m, cfg, margem=None, cesta="unico", **kw):
    """Encontra o parâmetro que leva a margem ao alvo. `margem(coe, preco)` vem do módulo de custos."""
    p = next(x for x in CATALOGO[chave].params if x.chave == parametro)
    margem = margem or (lambda c, pr: 100 - pr.valor)

    def g(x):
        c = montar(chave, T, cesta, **(kw | {parametro: x})); return margem(c, precificar(c, m, cfg)) - alvo
    xs = np.linspace(p.minimo, p.maximo, 25); atual = kw.get(parametro, p.padrao)
    xs = np.unique(np.r_[xs, atual]); ys = np.array([g(x) for x in xs])
    troca = [i for i in range(len(xs) - 1) if ys[i] == 0 or ys[i] * ys[i + 1] < 0]
    if not troca:
        n = lambda v: f"{v:.3f}".replace(".", ",")
        raise ValueError(f"Nenhum valor de '{p.rotulo}' entre {p.minimo:g} e {p.maximo:g} atinge a margem pedida. "
                         f"A margem varia de {n(ys.min() + alvo)}% a {n(ys.max() + alvo)}%.")
    i = min(troca, key=lambda i: abs(.5 * (xs[i] + xs[i + 1]) - atual))   # raiz mais próxima do valor atual
    return float(brentq(g, xs[i], xs[i + 1], xtol=1e-6))
