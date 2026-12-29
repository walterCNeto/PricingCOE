"""Curvas, volatilidade, ativos e correlação.

Todas as taxas internas são contínuas em anos. O nível 100 representa o fixing
inicial de cada ativo, e o nominal do COE também é 100.
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class Curva:
    prazos: tuple
    taxas: tuple            # zero contínua

    @classmethod
    def plana(cls, taxa, base="continua"):
        return cls.pontos([1.0], [taxa], base)

    @classmethod
    def pontos(cls, prazos, taxas, base="continua"):
        t, r = np.asarray(prazos, float), np.asarray(taxas, float)
        if len(t) != len(r) or len(t) == 0:
            raise ValueError("Prazos e taxas precisam ter o mesmo tamanho.")
        if np.any(t <= 0) or np.any(np.diff(t) <= 0):
            raise ValueError("Os prazos precisam ser positivos e crescentes.")
        if base == "252":                       # exponencial 252, padrão do DI
            r = np.log1p(r)
        elif base == "linear360":               # padrão do cupom cambial
            r = np.log1p(r * t * 365 / 360) / t
        elif base != "continua":
            raise ValueError(f"Base desconhecida, {base}")
        return cls(tuple(t), tuple(r))

    def acum(self, t):
        """Integral da taxa até t (forward constante entre vértices)."""
        t = np.asarray(t, float)
        x = np.r_[0.0, self.prazos]
        y = np.r_[0.0, np.multiply(self.prazos, self.taxas)]
        return np.where(t > x[-1], self.taxas[-1] * t, np.interp(t, x, y))

    def df(self, t):
        return np.exp(-self.acum(t))

    def z(self, t):
        return self.acum(t) / np.maximum(t, 1e-12) if np.all(np.asarray(t) > 0) else self.taxas[0]

    def deslocar(self, choque):
        return Curva(self.prazos, tuple(np.add(self.taxas, choque)))


def _satura(k, atm, t):
    lim = 3 * atm * np.sqrt(np.maximum(t, 1e-9))
    return lim * np.tanh(k / lim)


@dataclass(frozen=True)
class Volatilidade:
    """sigma(k, T) = atm(T) + skew(T) k + conv(T) k², com k = ln(K/F).

    O k entra saturado de forma suave, u = L tanh(k/L) com L de 3 desvios, para a asa
    não explodir e a densidade implícita não ganhar saltos.
    """
    prazos: tuple
    atm: tuple
    skew: tuple
    conv: tuple

    @classmethod
    def plana(cls, vol, skew=0.0, conv=0.0):
        return cls((1.0,), (float(vol),), (float(skew),), (float(conv),))

    @classmethod
    def de_deltas(cls, prazos, atm, c25, p25, c10=None, p10=None):
        """Ajusta skew e convexidade a cotações por delta forward (atm no forward)."""
        sk, cv = [], []
        for i, t in enumerate(prazos):
            ks, vs = [], []
            for d, serie, s in ((.25, c25, 1), (.25, p25, -1), (.10, c10, 1), (.10, p10, -1)):
                if serie is None:
                    continue
                v = serie[i]
                ks.append(s * -norm.ppf(d) * v * np.sqrt(t) + .5 * v * v * t)
                vs.append(v)
            ks, vs = _satura(np.array(ks), atm[i], t), np.array(vs)
            b, *_ = np.linalg.lstsq(np.c_[ks, ks ** 2], vs - atm[i], rcond=None)
            sk.append(b[0]); cv.append(b[1])
        return cls(tuple(prazos), tuple(atm), tuple(sk), tuple(cv))

    @property
    def constante(self):
        return len(self.prazos) == 1 and self.skew[0] == 0 and self.conv[0] == 0

    @property
    def tem_smile(self):
        return any(self.skew) or any(self.conv)

    def atm_t(self, t):
        t = np.maximum(np.asarray(t, float), 1e-9)
        x = np.asarray(self.prazos); w = np.square(self.atm) * x
        wt = np.where(t <= x[0], self.atm[0] ** 2 * t,
                      np.where(t >= x[-1], self.atm[-1] ** 2 * t, np.interp(t, x, w)))
        return np.sqrt(wt / t)

    def vol(self, k, t):
        a = self.atm_t(t)
        k = _satura(k, a, t)
        v = a + np.interp(t, self.prazos, self.skew) * k + np.interp(t, self.prazos, self.conv) * k * k
        return np.maximum(v, .1 * a)

    def var_local(self, k, t):
        """Variância local de Dupire escrita em variância total (Gatheral)."""
        t = max(float(t), 1 / 104); hk, ht = 1e-3, min(1e-3, t / 4)
        w = lambda kk, tt: self.vol(kk, tt) ** 2 * tt
        w0 = w(k, t)
        dt = (w(k, t + ht) - w(k, t - ht)) / (2 * ht)
        up, dn = w(k + hk, t), w(k - hk, t)
        d1, d2 = (up - dn) / (2 * hk), (up - 2 * w0 + dn) / hk ** 2
        den = 1 - k / w0 * d1 + .25 * (-.25 - 1 / w0 + k * k / w0 ** 2) * d1 ** 2 + .5 * d2
        a2 = self.atm_t(t) ** 2
        return np.clip(dt / np.maximum(den, .05), .04 * a2, 9 * a2)

    def arbitragem(self, prazos=None):
        """Lista os prazos com densidade implícita negativa (borboleta) ou variância decrescente (calendário)."""
        ts = list(prazos or self.prazos); falhas = []; ant = None
        for t in ts:
            sd = float(self.atm_t(t)) * np.sqrt(t); k = np.linspace(-3 * sd, 3 * sd, 121); h = 1e-3
            w = lambda kk: self.vol(kk, t) ** 2 * t
            w0, u, d = w(k), w(k + h), w(k - h); d1, d2 = (u - d) / (2 * h), (u - 2 * w0 + d) / h ** 2
            g = (1 - k * d1 / (2 * w0)) ** 2 - d1 ** 2 / 4 * (1 / w0 + .25) + d2 / 2
            if g.min() < 0: falhas.append((t, "borboleta"))
            if ant is not None and np.any(w(k) < self.vol(k, ant) ** 2 * ant - 1e-10): falhas.append((t, "calendário"))
            ant = t
        return falhas

    def deslocar(self, choque):
        return replace(self, atm=tuple(np.maximum(np.add(self.atm, choque), 1e-4)))


@dataclass(frozen=True)
class Ativo:
    """Ativo subjacente.

    renda      dividendos, cupom cambial ou juro real, conforme a classe
    taxa_ext   curva da moeda do ativo, preenchida apenas em quanto
    rho_fx     correlação entre o ativo e o câmbio em BRL por moeda estrangeira
    """
    nome: str
    vol: Volatilidade
    renda: Curva
    classe: str = "acoes"          # chave da tabela de FEPF
    taxa_ext: Curva | None = None
    rho_fx: float = 0.0
    vol_fx: float = 0.0
    spot: float = 100.0            # nível corrente, com fixing inicial em 100

    @property
    def quanto(self):
        return self.taxa_ext is not None

    def carrego(self, r: Curva, t):
        """Integral do carrego neutro ao risco até t."""
        t = np.asarray(t, float)
        base = self.taxa_ext if self.quanto else r
        aj = self.rho_fx * self.vol_fx * self.vol.atm_t(t) * t if self.quanto else 0.0
        return base.acum(t) - self.renda.acum(t) - aj


@dataclass(frozen=True)
class Mercado:
    di: Curva                      # desconto das opções
    captacao: Curva                # FTP, desconto da parcela de caixa
    ativos: tuple
    corr: tuple = field(default=())

    def __post_init__(self):
        object.__setattr__(self, "ativos", tuple(self.ativos))
        n = len(self.ativos)
        c = np.eye(n) if len(self.corr) == 0 else np.asarray(self.corr, float)
        if c.shape != (n, n) or not np.allclose(c, c.T) or not np.allclose(np.diag(c), 1):
            raise ValueError("Matriz de correlação inválida.")
        if np.linalg.eigvalsh(c).min() < -1e-10:
            raise ValueError("A matriz de correlação não é positiva semidefinida.")
        object.__setattr__(self, "corr", tuple(map(tuple, c)))

    def com(self, **kw):
        return replace(self, **kw)

    def mapear(self, f):
        return replace(self, ativos=tuple(f(a) for a in self.ativos))


# ---------------------------------------------------------------- atalhos
def ativo_moeda(nome, vol, cupom_cambial):
    return Ativo(nome, vol, cupom_cambial, classe="cambio")


def ativo_quanto(nome, vol, taxa_ext, renda, rho_fx, vol_fx, classe="acoes"):
    return Ativo(nome, vol, renda, classe, taxa_ext, rho_fx, vol_fx)


def ativo_inflacao(vol, juro_real):
    """Número-índice do IPCA, com o juro real no papel de renda (Jarrow-Yildirim reduzido)."""
    return Ativo("IPCA", vol, juro_real, classe="juros")


def ativo_cdi(vol_taxa, prazo, reversao=0.0):
    """CDI acumulado sob taxa curta gaussiana.

    Sob a medida a termo, o fator acumulado é lognormal com média 1/P(0,T), de modo
    que a fórmula de Black vale com a vol equivalente calculada aqui.
    """
    a, t = reversao, prazo
    v = vol_taxa ** 2 * t ** 3 / 3 if a < 1e-8 else \
        vol_taxa ** 2 / a ** 2 * (t - 2 * (1 - np.exp(-a * t)) / a + (1 - np.exp(-2 * a * t)) / (2 * a))
    return Ativo("CDI acumulado", Volatilidade.plana(np.sqrt(v / t)), Curva.plana(0.0), classe="juros")
