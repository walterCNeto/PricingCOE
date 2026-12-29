"""Custos entre o preço dos hedges e o preço de venda, seguindo a aula 5.

Preço do produto = preço dos hedges + custos (operação, distribuição, hedge
imperfeito, capital, crédito e caixa). Tudo em % do nominal, a valor presente.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np

# Tabelas da aula 5 (normas vigentes à época do curso)
FEPF = {"juros": (0.0, .005, .015), "cambio": (.01, .05, .075), "acoes": (.06, .08, .10), "outros": (.10, .12, .15)}
CVA_ANOS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20)
CVA_FPR50 = (.20, .39, .57, .74, .90, 1.06, 1.21, 1.35, 1.48, 1.61, 1.73, 1.84, 1.95, 2.06, 2.15, 2.58)
CVA_FPR85 = (.12, .23, .33, .44, .53, .62, .71, .79, .87, .94, 1.02, 1.08, 1.15, 1.21, 1.27, 1.52)
CVA_FPR100 = (.10, .19, .28, .37, .45, .53, .60, .67, .74, .80, .86, .92, .98, 1.03, 1.08, 1.29)
HEDGES = {"back_to_back": "Back-to-back em balcão", "dinamico_balcao": "Hedge dinâmico em balcão", "dinamico_bolsa": "Hedge dinâmico em bolsa"}


def fepf(classe, T): return FEPF[classe][0 if T < 1 else 1 if T <= 5 else 2]


def acrescimo_cva(T, fpr):
    lin = [np.interp(T, CVA_ANOS, x) for x in (CVA_FPR50, CVA_FPR85, CVA_FPR100)]
    return float(np.interp(fpr, (.5, .85, 1.0), lin)) if fpr >= .5 else 0.0


@dataclass(frozen=True)
class Custos:
    distribuicao: float = 1.0        # % flat
    operacional: float = 0.20        # % flat
    outros_aa: float = 0.0           # % a.a. (impostos e demais)
    hedge: str = "back_to_back"
    bid_offer_vol: float = 0.0       # p.p. de vol sobre o vega (hedge imperfeito)
    fator_capital: float = .11
    custo_capital: float = .10       # a.a., acima da remuneração do próprio capital
    fpr_contraparte: float = .50
    fpr_caixa: float = 0.0           # 0 no Tesouro/BC e 0,5 em IF parceira
    capital_mercado: float = .08     # % da exposição delta no hedge dinâmico
    exposicao_delta: float = 0.5     # delta médio por unidade de nominal no hedge dinâmico
    negociacao: float = .0005        # custo por giro da exposição, em bolsa
    giros_ano: float = 12.0
    margem_bolsa: float = .15        # % da exposição depositada
    custo_margem: float = .01        # custo do caixa menos remuneração da margem, a.a.
    spread_contraparte: float = .01  # CDS da contraparte do hedge, a.a.
    fva_captacao: float = 0.0        # captação menos livre de risco, a.a.
    fva_aplicacao: float = 0.0       # aplicação menos livre de risco, a.a.


def _anuidade(curva, T):
    g = np.linspace(0, T, 101); d = curva.df(g)
    return float(np.sum(.5 * (d[1:] + d[:-1]) * np.diff(g)))


def apurar(preco, m, T, c: Custos, vega=0.0, classe="acoes", exposicao=None):
    """Devolve o dicionário de custos e as margens.

    exposicao  (EPE, ENE) descontadas da opção comprada no hedge, em % do nominal. Sem ela,
               usa o prêmio, resultado exato quando a opção nunca fica negativa.
    """
    A = _anuidade(m.di, T); op = preco.opcoes
    epe, ene = exposicao if exposicao is not None else (max(op, 0.0), max(-op, 0.0))
    cap_caixa = max(preco.caixa, 0) * c.fator_capital * c.fpr_caixa
    d = {"Distribuição": c.distribuicao, "Operacional": c.operacional, "Impostos e outros": c.outros_aa * A,
         "Bid-offer do hedge": abs(vega) * c.bid_offer_vol}
    if c.hedge == "back_to_back":
        cap = (max(op, 0) + 100 * fepf(classe, T)) * c.fator_capital * c.fpr_contraparte * (1 + acrescimo_cva(T, c.fpr_contraparte))
        d["CVA"] = epe * c.spread_contraparte * T
        d["FVA"] = (epe * c.fva_captacao - ene * c.fva_aplicacao) * T
    else:
        ex = 100 * c.exposicao_delta; cap = ex * c.capital_mercado
        d["CVA"] = d["FVA"] = 0.0
        if c.hedge == "dinamico_bolsa":
            cap += ex * c.margem_bolsa * c.fator_capital * .02
            d["Negociação do hedge"] = ex * c.negociacao * c.giros_ano * A
            d["Margem depositada"] = ex * c.margem_bolsa * c.custo_margem * A
        else:
            cap += 100 * fepf(classe, T) * c.fator_capital * c.fpr_contraparte
            d["Negociação do hedge"] = ex * c.negociacao * c.giros_ano * A
    d["Capital do hedge"] = cap * c.custo_capital * A
    d["Capital do caixa"] = cap_caixa * c.custo_capital * A
    total = sum(d.values()); bruta = 100 - preco.valor
    return dict(custos=d, total=total, margem_bruta=bruta, margem=bruta - total, margem_aa=(bruta - total) / T,
                capital=cap + cap_caixa, param=asdict(c))
