"""Exposição de contraparte do hedge comprado (EE, NEE, PFE, EPE), CVA e FVA."""
import numpy as np
from dataclasses import replace
from scipy.stats import norm
from .pernas import Contexto


def ee_normal(mu, sig):
    """EE quando o MtM é normal com média mu e desvio sig."""
    return mu * norm.cdf(mu / sig) + sig * norm.pdf(mu / sig)


def pfe_normal(mu, sig, alfa=.95): return np.maximum(mu + sig * norm.ppf(alfa), 0)


def epe_ndf(sigma, T):
    """EPE para MtM normal de média zero e vol sigma√t, isto é, 2σ√T / (3√(2π))."""
    return 2 * sigma * np.sqrt(T) / (3 * np.sqrt(2 * np.pi))


def valor_opcoes(coe, m, t0, S):
    """Valor em t0 do pacote de opções em um vetor de níveis, ou None sem fórmula fechada."""
    if coe.cesta != "unico": return None
    ctx = Contexto(m, t0); v = np.zeros_like(S, float)
    for p in coe.pernas:
        if p.conta == "caixa": continue
        x = p.fechada(ctx, S)
        if x is None: return None
        v = v + p.qtd * x
    return v


def perfil(coe, m, alfa=.95, passos=24, n=20_000, semente=11):
    """Perfis descontados por trajetória do ativo. Devolve None se não há fórmula fechada."""
    a = m.ativos[0]
    if valor_opcoes(coe, m, 0.0, np.array([a.spot])) is None: return None
    ts = np.linspace(0, coe.prazo, passos + 1)[:-1]; rng = np.random.default_rng(semente)
    z = rng.standard_normal((n // 2, passos)); z = np.vstack([z, -z]); W = np.cumsum(z, 1)
    out = []
    for i, t in enumerate(ts):
        if t == 0: mt = valor_opcoes(coe, m, 0.0, np.array([a.spot])) * np.ones(n)
        else:
            v = a.vol.atm_t(t); x = W[:, i - 1] / np.sqrt(i)
            S = a.spot * np.exp(float(a.carrego(m.di, t)) - .5 * v * v * t + v * np.sqrt(t) * x)
            g = np.exp(np.linspace(np.log(S.min()), np.log(S.max()), 301)); y = valor_opcoes(coe, m, t, g)
            if y is None: return None               # o valor passa a depender do histórico
            mt = np.interp(S, g, y)
        d = float(m.di.df(t))
        out.append((t, np.maximum(mt, 0).mean() * d, np.maximum(-mt, 0).mean() * d, max(np.quantile(mt, alfa), 0)))
    o = np.array(out); T = coe.prazo; dt = T / passos
    return dict(t=o[:, 0], EE=o[:, 1], NEE=o[:, 2], PFE=o[:, 3], EPE=o[:, 1].sum() * dt / T, ENE=o[:, 2].sum() * dt / T)
