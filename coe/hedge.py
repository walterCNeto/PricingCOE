"""Simulação do delta hedge do emissor, com vol implícita e vol realizada distintas."""
import numpy as np
from .exposicao import valor_opcoes


def delta_hedge(coe, m, vol_realizada, deriva=None, intervalo=1, custo=0.0, n=2_000, semente=5):
    """P&L final do emissor que vende o pacote de opções pelo valor de modelo e replica por delta.

    O delta usa a vol implícita do mercado, e o ativo se move com vol_realizada.
    custo é proporcional ao volume negociado. Em quanto, o risco cambial do P&L fica de fora.
    """
    a = m.ativos[0]; T = coe.prazo; nt = max(2, int(round(252 * T))); dt = T / nt
    s0 = np.array([a.spot]); v0 = valor_opcoes(coe, m, 0.0, s0)
    if v0 is None or valor_opcoes(coe, m, T / 2, s0) is None or valor_opcoes(coe, m, T, s0) is None:
        raise ValueError("O delta hedge exige estrutura com fórmula fechada e ativo único.")
    rng = np.random.default_rng(semente); S = np.full(n, a.spot); lim = max(vol_realizada, float(a.vol.atm_t(T))) * np.sqrt(T) * 6
    grade = a.spot * np.exp(np.linspace(-lim, lim, 801)); h = 1e-3
    B = lambda t: float(a.carrego(m.di, t)); R = lambda t: float(m.di.acum(t))
    def delta(t, S):
        d = (valor_opcoes(coe, m, t, grade * (1 + h)) - valor_opcoes(coe, m, t, grade * (1 - h))) / (2 * h * grade)
        return np.interp(S, grade, d)
    q = delta(0.0, S); cx = v0[0] - q * S - custo * np.abs(q) * S; exemplo = [(0.0, S[0], q[0])]
    for i in range(1, nt + 1):
        t0, t1 = (i - 1) * dt, i * dt; r = R(t1) - R(t0); b = B(t1) - B(t0)
        S1 = S * np.exp((b if deriva is None else deriva * dt) - .5 * vol_realizada ** 2 * dt + vol_realizada * np.sqrt(dt) * rng.standard_normal(n))
        cx = cx * np.exp(r) + q * S1 * (np.exp(r - b) - 1); S = S1       # renda do ativo (r - b) recebida
        if i < nt and i % intervalo == 0:
            nq = delta(t1, S); cx -= (nq - q) * S + custo * np.abs(nq - q) * S; q = nq
        exemplo.append((t1, S[0], q[0]))
    pnl = cx + q * S - custo * np.abs(q) * S - valor_opcoes(coe, m, T, S)
    return dict(pnl=pnl * np.exp(-R(T)), premio=float(v0[0]), exemplo=np.array(exemplo))
