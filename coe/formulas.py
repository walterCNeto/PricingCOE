"""Fórmulas fechadas. S pode ser vetor. R é ∫r, B é ∫carrego e t o prazo."""
import numpy as np
from scipy.stats import norm

N = norm.cdf


def bs(cp, S, K, t, R, B, v):
    """Black-Scholes generalizado (Garman-Kohlhagen quando B = (r - rf) t)."""
    S = np.asarray(S, float); w = 1 if cp == "C" else -1
    if t <= 0:
        return np.maximum(w * (S - K), 0.0)
    if K <= 0:
        return (np.exp(B - R) * S - K * np.exp(-R)) if cp == "C" else np.zeros_like(S)
    s = v * np.sqrt(t)
    d1 = (np.log(S / K) + B) / s + .5 * s
    return w * (S * np.exp(B - R) * N(w * d1) - K * np.exp(-R) * N(w * (d1 - s)))


def digital(cp, S, K, t, R, B, v):
    S = np.asarray(S, float); w = 1 if cp == "C" else -1
    if t <= 0:
        return (S >= K if cp == "C" else S < K).astype(float)
    s = v * np.sqrt(t)
    return np.exp(-R) * N(w * ((np.log(S / K) + B) / s - .5 * s))


def quanto(cp, Ep, S, K, t, r, rf, q, vs, ve, rho):
    """Opção quanto na notação da planilha do curso (câmbio fixado em Ep)."""
    return Ep * bs(cp, S, K, t, r * t, (rf - q - rho * vs * ve) * t, vs)


def barreira(cp, tipo, direcao, S, K, H, t, r, b, v, rebate=0.0):
    """Reiner-Rubinstein com monitoramento contínuo.

    tipo 'in' ou 'out', direcao 'up' ou 'down'. Rebate pago no vencimento para 'in'
    e no toque para 'out'.
    """
    S = np.asarray(S, float)
    tocou = S >= H if direcao == "up" else S <= H
    van = bs(cp, S, K, t, r * t, b * t, v)
    if t <= 0:
        return np.where(tocou == (tipo == "in"), van, rebate)
    s = v * np.sqrt(t); mu = (b - v * v / 2) / v ** 2; lam = np.sqrt(np.maximum(mu * mu + 2 * r / v ** 2, 0))
    f, e = (1 if cp == "C" else -1), (1 if direcao == "down" else -1)
    x1 = np.log(S / K) / s + (1 + mu) * s; x2 = np.log(S / H) / s + (1 + mu) * s
    y1 = np.log(H * H / (S * K)) / s + (1 + mu) * s; y2 = np.log(H / S) / s + (1 + mu) * s
    z = np.log(H / S) / s + lam * s
    dq, dr, h = np.exp((b - r) * t), np.exp(-r * t), H / S
    A = f * S * dq * N(f * x1) - f * K * dr * N(f * (x1 - s))
    Bb = f * S * dq * N(f * x2) - f * K * dr * N(f * (x2 - s))
    C = f * S * dq * h ** (2 * mu + 2) * N(e * y1) - f * K * dr * h ** (2 * mu) * N(e * (y1 - s))
    D = f * S * dq * h ** (2 * mu + 2) * N(e * y2) - f * K * dr * h ** (2 * mu) * N(e * (y2 - s))
    E = rebate * dr * (N(e * (x2 - s)) - h ** (2 * mu) * N(e * (y2 - s)))
    F = rebate * (h ** (mu + lam) * N(e * z) + h ** (mu - lam) * N(e * (z - 2 * lam * s)))
    acima = K >= H
    if direcao == "down":
        ent = (C if acima else A - Bb + D) if cp == "C" else (Bb - C + D if acima else A)
    else:
        ent = (A if acima else Bb - C + D) if cp == "C" else (A - Bb + D if acima else C)
    viva = ent + E if tipo == "in" else A - ent + F
    return np.where(tocou, van if tipo == "in" else rebate, viva)


def asiatica_tw(cp, S, K, t, r, b, v):
    """Turnbull-Wakeman, média aritmética contínua desde o início."""
    b = b if abs(b) > 1e-6 else 1e-6
    m1 = (np.exp(b * t) - 1) / (b * t)
    m2 = 2 * np.exp((2 * b + v * v) * t) / ((b + v * v) * (2 * b + v * v) * t * t) \
        + 2 / (b * t * t) * (1 / (2 * b + v * v) - np.exp(b * t) / (b + v * v))
    bA = np.log(m1) / t
    return bs(cp, S, K, t, r * t, bA * t, np.sqrt(np.log(m2) / t - 2 * bA))
