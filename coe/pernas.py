"""Pernas (componentes) que, somadas, formam qualquer COE.

Cada perna sabe produzir seus fluxos em uma simulação e, quando existe, seu valor
em fórmula fechada. O sinal da quantidade segue a ótica do investidor, então a
opção que ele vende tem quantidade negativa.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from . import formulas as f


class Contexto:
    """Mercado visto na data t0, com um único ativo, para as fórmulas fechadas."""

    def __init__(self, mercado, t0=0.0):
        self.m, self.t0, self.a = mercado, t0, mercado.ativos[0]

    def args(self, T):
        t = T - self.t0
        return t, float(self.m.di.acum(t)), float(self.a.carrego(self.m.di, t))

    def vol(self, S, K, T):
        t, _, B = self.args(T)
        return self.a.vol.vol(np.log(K / np.asarray(S, float)) - B, max(t, 1e-9))

    def vanilla(self, cp, S, K, T):
        t, R, B = self.args(T)
        return f.bs(cp, S, K, t, R, B, self.vol(S, K, T) if t > 0 and K > 0 else 1.0)

    def digital(self, cp, S, K, T):
        """Digital por derivada do preço em K, o que carrega o efeito do smile."""
        t, R, B = self.args(T)
        if t <= 0 or not self.a.vol.tem_smile:
            return f.digital(cp, S, K, t, R, B, self.vol(S, K, T) if t > 0 else 1.0)
        h = 1e-4 * K
        c = (self.vanilla("C", S, K - h, T) - self.vanilla("C", S, K + h, T)) / (2 * h)
        return c if cp == "C" else np.exp(-R) - c


@dataclass
class Perna:
    nome: str = ""
    qtd: float = 1.0
    conta = "opcao"             # 'caixa' desconta pelo FTP e 'opcao' pelo DI

    def datas(self):            # datas de observação
        return []

    continua = False            # exige ponte browniana

    def fechada(self, ctx, S):  # valor por unidade de qtd, ou None
        return None

    def fluxos(self, tr):       # lista de (data, valor por trajetória, conta)
        raise NotImplementedError

    def final(self):
        return self.T


@dataclass
class Caixa(Perna):
    T: float = 1.0
    valor: float = 100.0
    conta = "caixa"

    def fechada(self, ctx, S):
        return self.valor * float(ctx.m.captacao.df(self.T - ctx.t0)) * np.ones_like(np.asarray(S, float))

    def fluxos(self, tr):
        return [(self.T, np.full(tr.n, self.valor), "caixa")]


@dataclass
class CuponsFixos(Perna):
    pagamentos: tuple = ()      # ((t, valor), ...)
    conta = "caixa"

    def fechada(self, ctx, S):
        v = sum(c * float(ctx.m.captacao.df(t - ctx.t0)) for t, c in self.pagamentos if t > ctx.t0)
        return v * np.ones_like(np.asarray(S, float))

    def fluxos(self, tr):
        return [(t, np.full(tr.n, c), "caixa") for t, c in self.pagamentos if t > tr.t0]

    def final(self):
        return max(t for t, _ in self.pagamentos)


@dataclass
class Vanilla(Perna):
    cp: str = "C"
    K: float = 100.0
    T: float = 1.0

    def datas(self): return [self.T]

    def fechada(self, ctx, S): return ctx.vanilla(self.cp, S, self.K, self.T)

    def fluxos(self, tr):
        s = tr.em(self.T)
        return [(self.T, np.maximum((s - self.K) * (1 if self.cp == "C" else -1), 0), "opcao")]


@dataclass
class Digital(Perna):
    """Paga 1 se S >= K (call) ou S < K (put)."""
    cp: str = "C"
    K: float = 100.0
    T: float = 1.0

    def datas(self): return [self.T]

    def fechada(self, ctx, S): return ctx.digital(self.cp, S, self.K, self.T)

    def fluxos(self, tr):
        s = tr.em(self.T)
        return [(self.T, (s >= self.K if self.cp == "C" else s < self.K).astype(float), "opcao")]


@dataclass
class Barreira(Perna):
    """Opção com barreira. obs 'vencimento' (europeia) ou 'continua' (americana).

    H2 é uma segunda barreira de knock-out, do lado oposto, usada só na contínua.
    """
    cp: str = "P"
    K: float = 100.0
    H: float = 50.0
    T: float = 1.0
    tipo: str = "in"
    direcao: str = "down"
    obs: str = "continua"
    H2: float | None = None

    @property
    def continua(self): return self.obs == "continua"

    def datas(self): return [self.T]

    def _paga_acima(self):      # região de pagamento na barreira europeia
        return (self.direcao == "up") == (self.tipo == "in")

    def fechada(self, ctx, S):
        K, H, T = self.K, self.H, self.T
        if self.continua:
            if not ctx.a.vol.constante or self.H2 is not None:
                return None
            t, R, B = ctx.args(T)
            if t <= 0:
                return f.barreira(self.cp, self.tipo, self.direcao, S, K, H, 0, 0, 0, 1)
            return f.barreira(self.cp, self.tipo, self.direcao, S, K, H, t, R / t, B / t, ctx.a.vol.atm[0])
        V, D = ctx.vanilla, ctx.digital
        S = np.asarray(S, float)
        if self.cp == "C":
            acima = V("C", S, H, T) + (H - K) * D("C", S, H, T) if H > K else V("C", S, K, T)
            return acima if self._paga_acima() else V("C", S, K, T) - acima
        abaixo = V("P", S, H, T) + (K - H) * D("P", S, H, T) if H < K else V("P", S, K, T)
        return V("P", S, K, T) - abaixo if self._paga_acima() else abaixo

    def fluxos(self, tr):
        s = tr.em(self.T)
        pay = np.maximum((s - self.K) * (1 if self.cp == "C" else -1), 0)
        if self.continua:
            toque = tr.toque(self.H, self.direcao, self.T)
            if self.H2 is not None:
                toque = toque | tr.toque(self.H2, "down" if self.direcao == "up" else "up", self.T)
            ativa = toque if self.tipo == "in" else ~toque
        else:
            ativa = s >= self.H if self._paga_acima() else s < self.H
        return [(self.T, pay * ativa, "opcao")]


@dataclass
class TabelaPayoff(Perna):
    """Payoff europeu livre, linear por partes, dado por pontos (nível, pagamento).

    Dois pontos com o mesmo nível criam um salto. Fora dos extremos o payoff segue
    a inclinação do primeiro e do último trecho.
    """
    pontos: tuple = ((0.0, 0.0), (100.0, 0.0), (200.0, 100.0))
    T: float = 1.0

    def __post_init__(self):
        p = [(float(x), float(y)) for x, y in self.pontos]
        if len(p) < 2 or any(b[0] < a[0] for a, b in zip(p, p[1:])):
            raise ValueError("A tabela precisa de ao menos dois pontos em ordem crescente.")
        if p[0][0] == p[1][0] or p[-1][0] == p[-2][0]:
            raise ValueError("O primeiro e o último trecho não podem ser saltos.")
        self.pontos = tuple(p)

    def datas(self): return [self.T]

    def replica(self):
        """(constante, inclinação inicial, calls [(K, q)], digitais [(K, q)])."""
        p = self.pontos; incl, saltos, calls = [], [], []
        for (x0, y0), (x1, y1) in zip(p, p[1:]):
            if x1 == x0: saltos.append((x0, y1 - y0))
            else: incl.append((x0, (y1 - y0) / (x1 - x0)))
        m0 = incl[0][1]
        for (_, a), (x, b) in zip(incl, incl[1:]):
            if abs(b - a) > 1e-14: calls.append((x, b - a))
        return p[0][1] - m0 * p[0][0], m0, calls, saltos

    def fechada(self, ctx, S):
        c, m, calls, dig = self.replica()
        t, R, B = ctx.args(self.T); S = np.asarray(S, float)
        return (c * np.exp(-R) + m * S * np.exp(B - R)
                + sum(q * ctx.vanilla("C", S, K, self.T) if K > 0 else q * S * np.exp(B - R) for K, q in calls)
                + sum(q * ctx.digital("C", S, K, self.T) for K, q in dig))

    def payoff(self, s):
        c, m, calls, dig = self.replica()
        return c + m * s + sum(q * np.maximum(s - K, 0) for K, q in calls) + sum(q * (s >= K) for K, q in dig)

    def fluxos(self, tr):
        return [(self.T, self.payoff(tr.em(self.T)), "opcao")]


@dataclass
class Asiatica(Perna):
    """Opção sobre a média aritmética das observações."""
    cp: str = "C"
    K: float = 100.0
    obs: tuple = ()

    def datas(self): return list(self.obs)

    def fluxos(self, tr):
        m = np.mean([tr.em(t) for t in self.obs], axis=0)
        return [(self.obs[-1], np.maximum((m - self.K) * (1 if self.cp == "C" else -1), 0), "opcao")]

    def final(self): return self.obs[-1]


@dataclass
class RangeAccrual(Perna):
    """Paga no fim a fração de observações com o ativo dentro do intervalo."""
    inf: float = 60.0
    sup: float = 1e9
    obs: tuple = ()

    def datas(self): return list(self.obs)

    def fechada(self, ctx, S):
        T = self.obs[-1]; dfT = np.exp(-ctx.args(T)[1]); S = np.asarray(S, float); v = 0.0
        if self.obs[0] <= ctx.t0:
            return None
        for t in self.obs:
            fd = dfT / np.exp(-ctx.args(t)[1])
            v = v + fd * (ctx.digital("C", S, self.inf, t) - (ctx.digital("C", S, self.sup, t) if self.sup < 1e6 else 0))
        return v / len(self.obs)

    def fluxos(self, tr):
        x = np.mean([(tr.em(t) >= self.inf) & (tr.em(t) < self.sup) for t in self.obs], axis=0)
        return [(self.obs[-1], x, "opcao")]

    def final(self): return self.obs[-1]


@dataclass
class Cliquet(Perna):
    """Soma dos retornos por subperíodo com limites locais e globais (em %)."""
    obs: tuple = ()
    piso_local: float = -10.0
    teto_local: float = 10.0
    piso: float = 5.0
    teto: float = 200.0

    def datas(self): return list(self.obs)

    def fluxos(self, tr):
        s = [np.full(tr.n, 100.0)] + [tr.em(t) for t in self.obs]
        soma = sum(np.clip(100 * (b / a - 1), self.piso_local, self.teto_local) for a, b in zip(s, s[1:]))
        return [(self.obs[-1], np.clip(soma, self.piso, self.teto), "opcao")]

    def final(self): return self.obs[-1]


@dataclass
class Autocall(Perna):
    """Autocall, kick-out e phoenix. Inclui a devolução do principal.

    cupons        cupom acumulado (% do nominal) pago se houver resgate na data j
    cupom_period  cupom condicional periódico (phoenix), com barreira e memória
    protegido     se falso, o investidor vende uma put com knock-in na barreira ki
    """
    obs: tuple = ()
    gatilhos: tuple = ()
    cupons: tuple = ()
    cupom_period: float = 0.0
    barreira_cupom: float = 70.0
    memoria: bool = True
    protegido: bool = True
    ki: float = 50.0
    ki_obs: str = "continua"

    @property
    def continua(self): return not self.protegido and self.ki_obs == "continua"

    def datas(self): return list(self.obs)

    def fluxos(self, tr):
        vivo, out, devido = np.ones(tr.n, bool), [], np.zeros(tr.n)
        for j, t in enumerate(self.obs):
            if t <= tr.t0:
                continue
            s = tr.em(t); op = np.zeros(tr.n)
            if self.cupom_period:
                devido += self.cupom_period
                paga = vivo & (s >= self.barreira_cupom)
                op += np.where(paga, devido, 0)
                devido = np.where(s >= self.barreira_cupom, 0, devido if self.memoria else 0)
            cham = vivo & (s >= self.gatilhos[j])
            op += np.where(cham, self.cupons[j], 0); cx = np.where(cham, 100.0, 0)
            vivo = vivo & ~cham
            if j == len(self.obs) - 1:
                cx = cx + np.where(vivo, 100.0, 0)
                if not self.protegido:
                    ki = tr.toque(self.ki, "down", t) if self.ki_obs == "continua" else s < self.ki
                    op += np.where(vivo & ki, np.minimum(s - 100, 0), 0)
            out += [(t, cx, "caixa"), (t, op, "opcao")]
        return out

    def final(self): return self.obs[-1]


@dataclass
class RiscoCredito(Perna):
    """COE de crédito, em que o principal e a taxa de proteção dependem da entidade de referência."""
    T: float = 1.0
    intensidade: float = 0.02   # spread / (1 - recuperação)
    recuperacao: float = 0.4
    retorno: float = 0.0        # % pago no fim se não houver evento
    conta = "caixa"

    def fechada(self, ctx, S):
        t = self.T - ctx.t0; g = np.linspace(0, t, 201); q = np.exp(-self.intensidade * g)
        d = ctx.m.captacao.df(g)
        v = (100 + self.retorno) * d[-1] * q[-1] + 100 * self.recuperacao * np.sum(.5 * (d[1:] + d[:-1]) * -np.diff(q))
        return v * np.ones_like(np.asarray(S, float))

    def fluxos(self, tr):       # recuperação levada ao fim pela captação
        tau = tr.t0 + tr.rng.exponential(1 / max(self.intensidade, 1e-12), tr.n)
        cap = tr.m.captacao; ev = tau < self.T
        lev = cap.df(np.minimum(tau, self.T) - tr.t0) / cap.df(self.T - tr.t0)
        return [(self.T, np.where(ev, 100 * self.recuperacao * lev, 100 + self.retorno), "caixa")]
