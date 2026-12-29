"""Visão do investidor sob medida real, com IR e comparação com o CDI."""
import numpy as np
from .motor import simular, Config

FAIXAS = ((180, .225), (360, .20), (720, .175), (float("inf"), .15))   # tabela regressiva da renda fixa


def aliquota(anos):
    d = anos * 365
    return next(a for lim, a in FAIXAS if d <= lim)


def analisar(coe, m, retorno_esperado, cfg=Config(), perc_cdi=1.0):
    """retorno_esperado é a taxa contínua anual de cada ativo sob a medida real (na sua moeda, se quanto).

    Fluxos recebidos antes do prazo são reinvestidos no CDI líquido até o fim, para
    que trajetórias com resgate antecipado sejam comparáveis às demais.
    """
    ns = 1 if coe.cesta == "unico" else len(m.ativos)
    tr = simular(coe, m, cfg, deriva=list(np.broadcast_to(retorno_esperado, ns)))
    por_t = {}
    for p in coe.pernas:
        for t, x, _ in p.fluxos(tr):
            por_t[t] = por_t.get(t, 0) + p.qtd * x
    T = coe.prazo; bruto = np.zeros(tr.n); fim = np.zeros(tr.n); principal = np.full(tr.n, 100.0); saida = np.zeros(tr.n)
    autocall = any(type(p).__name__ == "Autocall" for p in coe.pernas); ts = sorted(por_t)
    for t in ts:
        x = por_t[t]
        if autocall:                                # o principal volta na data do resgate
            volta = np.zeros(tr.n)
            for p in coe.pernas:
                for tt, y, c in p.fluxos(tr):
                    if tt == t and c == "caixa": volta = volta + p.qtd * y
        else: volta = principal if t == ts[-1] else np.zeros(tr.n)
        ganho = x - volta; liq = x - np.maximum(ganho, 0) * aliquota(t)
        cresce = float(np.exp(m.di.acum(T) - m.di.acum(t)))
        fim += liq * (1 + (cresce ** perc_cdi - 1) * (1 - aliquota(max(T - t, 1e-9)))) if T > t else liq
        bruto += x; saida = np.where(volta > 0, t, saida)
    cdi = 100 * (1 + (np.exp(float(m.di.acum(T)) * perc_cdi) - 1) * (1 - aliquota(T)))
    aa = (np.maximum(fim, 1e-9) / 100) ** (1 / T) - 1
    return dict(bruto=bruto, liquido=fim, aa=aa, cdi_liquido=cdi, cdi_aa=(cdi / 100) ** (1 / T) - 1,
                p_supera_cdi=float(np.mean(fim > cdi)), p_so_principal=float(np.mean(np.abs(bruto - 100) < 1e-6)),
                p_perda=float(np.mean(bruto < 100 - 1e-6)), media=float(fim.mean()), saida=saida,
                quantis={q: float(np.quantile(aa, q)) for q in (.05, .25, .5, .75, .95)})
