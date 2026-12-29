"""Simulação e precificação."""
from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from .mercado import Curva
from .pernas import Contexto

CESTAS = {"unico": "Ativo único", "pior": "Pior da cesta (worst-of)", "melhor": "Melhor da cesta (best-of)", "media": "Média da cesta"}


@dataclass
class COE:
    nome: str
    prazo: float
    pernas: list
    cesta: str = "unico"
    modalidade: str = "Valor nominal protegido"

    def nec_simulacao(self, m):
        ctx = Contexto(m)
        return self.cesta != "unico" or any(p.fechada(ctx, 100.0) is None for p in self.pernas)


@dataclass(frozen=True)
class Config:
    n: int = 40_000             # trajetórias (pares antitéticos)
    semente: int = 7
    passos_ano: int = 12        # subpassos com vol constante
    passos_ano_vl: int = 52     # subpassos com vol local
    vol_local: bool = True      # usa Dupire quando há smile
    forcar_mc: bool = False     # simula mesmo com fórmula fechada


class Trajetorias:
    """Trajetórias da cesta a partir de t0. O tempo é medido desde a emissão."""

    def __init__(self, m, cesta, datas, T, cfg, t0=0.0, continua=False, deriva=None):
        self.m, self.cesta, self.t0, self.T = m, cesta, t0, T
        n = cfg.n - cfg.n % 2; self.n = n; na = len(m.ativos)
        if cesta == "unico" and na != 1:
            m = m.com(ativos=m.ativos[:1], corr=()); self.m = m; na = 1
        self.rng = np.random.default_rng(cfg.semente + 1)
        rng = np.random.default_rng(cfg.semente)
        vl = cfg.vol_local and any(a.vol.tem_smile for a in m.ativos)
        fut = sorted({round(float(t), 10) for t in list(datas) + [T] if t > t0 + 1e-12})
        ppa = cfg.passos_ano_vl if vl else (cfg.passos_ano if continua else 0)
        g = [t0]
        for t in fut:
            k = max(1, int(np.ceil((t - g[-1]) * ppa - 1e-9))); g += list(np.linspace(g[-1], t, k + 1)[1:])
        self.tempos = np.array(g); nt = len(g)
        L = np.linalg.cholesky(np.array(m.corr) + 1e-12 * np.eye(na))
        X = np.empty((nt, n, na)); X[0] = [np.log(a.spot) for a in m.ativos]
        self.var = np.zeros((nt, n if vl else 1, na))
        tau = self.tempos - t0
        fwd = np.array([[np.log(a.spot) + (a.carrego(m.di, u) if deriva is None else deriva[i] * u)
                         for i, a in enumerate(m.ativos)] for u in tau])
        for i in range(1, nt):
            z = rng.standard_normal((n // 2, na)); z = np.vstack([z, -z]) @ L.T
            dt = tau[i] - tau[i - 1]
            for j, a in enumerate(m.ativos):
                if vl and a.vol.tem_smile:
                    v = a.vol.var_local(X[i - 1, :, j] - fwd[i - 1, j], tau[i - 1] + .5 * dt) * dt
                else:
                    v = np.array([a.vol.atm_t(tau[i]) ** 2 * tau[i] - (a.vol.atm_t(tau[i - 1]) ** 2 * tau[i - 1] if i > 1 else 0)])
                    if v[0] < 0:
                        raise ValueError(f"A estrutura a termo de vol de {a.nome} tem variância forward negativa.")
                self.var[i, :, j] = v
                X[i, :, j] = X[i - 1, :, j] + fwd[i, j] - fwd[i - 1, j] - .5 * v + np.sqrt(v) * z[:, j]
        self.X = X
        self._idx = {round(float(t), 10): i for i, t in enumerate(self.tempos)}
        self._u = {}
        self._red = {"unico": lambda s: s[:, 0], "pior": lambda s: s.min(1),
                     "melhor": lambda s: s.max(1), "media": lambda s: s.mean(1)}[cesta]

    def _nivel(self, i): return self._red(np.exp(self.X[i]))

    def em(self, t):
        """Nível da cesta em t. Antes de t0, supõe caminho log-linear desde 100."""
        t = round(float(t), 10)
        if t <= self.t0 and t not in self._idx:
            s0 = np.array([a.spot for a in self.m.ativos])
            return np.full(self.n, self._red((100 * (s0 / 100) ** (t / self.t0))[None])[0])
        return self._nivel(self._idx[t])

    def toque(self, H, direcao, T):
        """Indicador de toque até T, com ponte browniana quando ela é válida."""
        fim = self._idx[round(float(T), 10)]; w = 1 if direcao == "up" else -1; h = np.log(H)
        niv = np.array([self._nivel(i) for i in range(fim + 1)])
        tocou = (w * (niv - H) >= 0).any(0)
        if not (self.cesta == "unico" or (self.cesta == "pior" and w < 0) or (self.cesta == "melhor" and w > 0)):
            return tocou                                    # média, só nas datas da malha
        surv = np.zeros(self.n)
        for i in range(1, fim + 1):
            a, b = w * (h - self.X[i - 1]), w * (h - self.X[i])
            p = np.where((a > 0) & (b > 0), np.exp(-2 * np.maximum(a, 0) * np.maximum(b, 0) / np.maximum(self.var[i], 1e-14)), 1.0)
            surv += np.log1p(-np.minimum(p, 1 - 1e-15)).sum(1)
        if (H, direcao) not in self._u:
            self._u[(H, direcao)] = self.rng.random(self.n)
        return tocou | (self._u[(H, direcao)] > np.exp(surv))


def simular(coe, m, cfg=Config(), t0=0.0, deriva=None):
    d = sorted({t for p in coe.pernas for t in p.datas()} | {p.final() for p in coe.pernas})
    return Trajetorias(m, coe.cesta, d, max(d + [coe.prazo]), cfg, t0, any(p.continua for p in coe.pernas), deriva)


@dataclass
class Preco:
    linhas: list                # dicts com componente, tipo, qtd, unitario, valor, erro, metodo
    caixa: float
    opcoes: float
    erro: float

    @property
    def valor(self): return self.caixa + self.opcoes


def precificar(coe, m, cfg=Config(), t0=0.0):
    ctx = Contexto(m, t0); tr = None; linhas = []; amostras = 0.0
    s0 = m.ativos[0].spot
    for p in coe.pernas:
        u = None
        if p.conta == "caixa" or (coe.cesta == "unico" and not cfg.forcar_mc):
            u = p.fechada(ctx, s0)
        if u is not None:
            cx, op, er, met = (float(u), 0.0, 0.0, "fechada") if p.conta == "caixa" else (0.0, float(u), 0.0, "fechada")
        else:
            tr = tr or simular(coe, m, cfg, t0)
            vc = vo = 0.0
            for t, x, conta in p.fluxos(tr):
                if conta == "caixa": vc = vc + x * float(m.captacao.df(t - t0))
                else: vo = vo + x * float(m.di.df(t - t0))
            v = (vc + vo) * np.ones(tr.n); par = .5 * (v[:tr.n // 2] + v[tr.n // 2:])
            amostras = amostras + p.qtd * par
            cx, op, er, met = float(np.mean(vc)), float(np.mean(vo)), par.std(ddof=1) / np.sqrt(len(par)), "simulação"
        linhas.append(dict(componente=p.nome or type(p).__name__, tipo=type(p).__name__, qtd=p.qtd, unitario=cx + op,
                           valor=p.qtd * (cx + op), erro=abs(p.qtd) * er, metodo=met, caixa=p.qtd * cx, opcao=p.qtd * op))
    erro = float(np.std(amostras, ddof=1) / np.sqrt(len(amostras))) if tr is not None else 0.0
    return Preco(linhas, sum(l["caixa"] for l in linhas), sum(l["opcao"] for l in linhas), erro)


# ---------------------------------------------------------------- sensibilidades
def _spot(m, i, fator):
    return m.com(ativos=tuple(replace(a, spot=a.spot * fator) if i in (None, k) else a for k, a in enumerate(m.ativos)))


def _alfa_corr(m, d):
    c = np.array(m.corr); fora = ~np.eye(len(c), dtype=bool); c[fora] = np.clip(c[fora] + d, -.999, .999)
    return m.com(corr=c)


def sensibilidades(coe, m, cfg=Config(), t0=0.0):
    """Diferenças finitas com números aleatórios comuns, em % do nominal."""
    pv = lambda mm, t=t0: precificar(coe, mm, cfg, t).valor
    base = pv(m); out = []
    ativos = m.ativos[:1] if coe.cesta == "unico" else m.ativos
    for i, a in enumerate(ativos):
        up, dn = pv(_spot(m, i, 1.01)), pv(_spot(m, i, .99))
        out += [(f"Delta {a.nome} (+1%)", (up - dn) / 2), (f"Gama {a.nome} (1%)", up - 2 * base + dn)]
        ch = lambda d: m.com(ativos=tuple(replace(b, vol=b.vol.deslocar(d)) if k == i else b for k, b in enumerate(m.ativos)))
        out.append((f"Vega {a.nome} (+1 p.p.)", (pv(ch(.005)) - pv(ch(-.005)))))
        rd = lambda d: m.com(ativos=tuple(replace(b, renda=b.renda.deslocar(d)) if k == i else b for k, b in enumerate(m.ativos)))
        out.append((f"Renda/cupom {a.nome} (+1 bp)", (pv(rd(5e-4)) - pv(rd(-5e-4))) / 10))
        if a.quanto:
            rh = lambda d: m.com(ativos=tuple(replace(b, rho_fx=float(np.clip(b.rho_fx + d, -1, 1))) if k == i else b for k, b in enumerate(m.ativos)))
            out.append((f"Correlação com câmbio {a.nome} (+1 p.p.)", (pv(rh(.05)) - pv(rh(-.05))) / 10))
    if coe.cesta != "unico" and len(m.ativos) > 1:
        out.append(("Correlação entre ativos (+1 p.p.)", pv(_alfa_corr(m, .01)) - base))
    out.append(("DV01 do DI (+1 bp)", (pv(m.com(di=m.di.deslocar(5e-4))) - pv(m.com(di=m.di.deslocar(-5e-4)))) / 10))
    out.append(("DV01 da captação (+1 bp)", (pv(m.com(captacao=m.captacao.deslocar(5e-4))) - pv(m.com(captacao=m.captacao.deslocar(-5e-4)))) / 10))
    out.append(("Teta (1 dia útil)", pv(m, t0 + 1 / 252) - base))
    return out


def mtm_grade(coe, m, tempos, niveis, cfg=Config(n=10_000)):
    """MtM da nota (sem margem) em uma grade de datas e níveis. Curvas mantidas por prazo.

    Em estruturas com trajetória, supõe barreira não tocada e nenhum resgate antes da data.
    """
    out = np.empty((len(tempos), len(niveis)))
    for i, t in enumerate(tempos):
        for j, s in enumerate(niveis):
            mm = m.mapear(lambda a: replace(a, spot=float(s)))
            out[i, j] = precificar(coe, mm, cfg, float(t)).valor
    return out
