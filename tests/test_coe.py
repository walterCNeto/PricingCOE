"""Validação do motor. Os números de referência vêm das planilhas do curso ou de identidades."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pytest
from dataclasses import replace
from coe import *
from coe import formulas as f
from coe.custos import fepf, acrescimo_cva
from coe.estruturas import CATALOGO
from coe.exposicao import ee_normal, epe_ndf, perfil
from coe.hedge import delta_hedge
from coe.investidor import analisar, aliquota

plano = lambda r=.14, ftp=.15, q=.05, v=.2, sk=0., cv=0.: Mercado(Curva.plana(r), Curva.plana(ftp), [Ativo("A", Volatilidade.plana(v, sk, cv), Curva.plana(q))])
MC = Config(n=100_000, forcar_mc=True, semente=3)


# ---- planilhas do curso
def test_bradesco_prova2():
    p = precificar(montar("call_spread", 2), plano())
    assert p.linhas[1]["valor"] == pytest.approx(18.6019, abs=1e-4)
    assert p.linhas[2]["valor"] == pytest.approx(-7.82458, abs=1e-4)
    assert 100 - p.caixa == pytest.approx(25.9182, abs=1e-4)
    assert 100 - p.valor == pytest.approx(15.1 + .0408078, abs=1e-4)     # fee de 15,1% e saldo da planilha


def test_citi_planilha_vanillas():
    V = lambda cp, K, v: f.bs(cp, 100, K, 1.5, .0945 * 1.5, (.0945 - .023) * 1.5, v)
    for cp, K, v, ref in (("C", 100, .145, 13.1717), ("C", 122.5, .16, 4.18993), ("P", 100, .145, 2.85547), ("P", 87, .135, .4425)):
        assert 1.05 * V(cp, K, v) == pytest.approx(ref, abs=1e-4)


def test_knockout_continuo_planilha():
    a = 1.55 * f.barreira("C", "out", "up", 100, 100, 122.5, 1.5, .095, .073, .12)
    b = 1.55 * f.barreira("P", "out", "down", 100, 100, 87, 1.5, .095, .073, .12)
    assert a == pytest.approx(4.61108, abs=1e-4) and b == pytest.approx(.692228, abs=1e-5)


def test_quanto_planilha():
    assert f.quanto("C", 1 / 4.25, 100, 100, 3, .082, .04, .02, .02, .17, .8) == pytest.approx(.998236, abs=1e-6)
    m = Mercado(Curva.plana(.082), Curva.plana(.082), [ativo_quanto("P", Volatilidade.plana(.02), Curva.plana(.04), Curva.plana(.02), .8, .17)])
    assert precificar(montar("capital_protegido", 3, part=100), m).opcoes / 4.25 == pytest.approx(.998236, abs=1e-6)


def test_tabelas_aula5():
    assert fepf("acoes", 2) == .08 and fepf("cambio", .5) == .01 and fepf("juros", 6) == .015
    assert acrescimo_cva(5, .5) == pytest.approx(.90) and acrescimo_cva(10, 1.0) == pytest.approx(.80)


def test_exposicao_normal():
    t = np.linspace(1e-9, 2, 20001); ee = ee_normal(0, .15 * np.sqrt(t))
    assert np.sum(.5 * (ee[1:] + ee[:-1]) * np.diff(t)) / 2 == pytest.approx(epe_ndf(.15, 2), rel=1e-4)


# ---- identidades
@pytest.mark.parametrize("cp,d,H,K", [(c, d, h, k) for c in "CP" for d, h in (("down", 85.), ("up", 118.)) for k in (75., 100., 130.)])
def test_paridade_barreira(cp, d, H, K):
    a = (100, K, H, 1.3, .1, .06, .22); van = f.bs(cp, 100, K, 1.3, .13, .078, .22)
    i, o = f.barreira(cp, "in", d, *a), f.barreira(cp, "out", d, *a)
    assert i + o == pytest.approx(van, abs=1e-10) and i >= -1e-10 and o >= -1e-10


def test_barreira_continua_contra_mc():
    for cp, d, H, tp in (("P", "down", 70., "in"), ("C", "up", 130., "out"), ("C", "down", 90., "out"), ("P", "up", 110., "in")):
        c = COE("x", 1., [Barreira("b", 1, cp, 100., H, 1., tp, d)]); a, q = precificar(c, plano()), precificar(c, plano(), MC)
        assert abs(a.valor - q.valor) < 4 * q.erro


def test_tabela_replica_call_spread():
    m = plano(sk=-.1, cv=.05); t = COE("t", 2., [Caixa("c", 1, 2., 100.), TabelaPayoff("p", 1, ((0, 0), (100, 0), (127.5, 27.5), (200, 27.5)), 2.)])
    assert precificar(t, m).valor == pytest.approx(precificar(montar("call_spread", 2), m).valor, abs=1e-9)


def test_barreira_europeia_igual_a_tabela():
    m = plano(sk=-.1, cv=.05); c = montar("straddle_ko", 1.5, part=100)
    t = TabelaPayoff("p", 1, ((0, 0), (50, 0), (87, 0), (87, 13), (100, 0), (122.5, 22.5), (122.5, 0), (200, 0)), 1.5)
    assert precificar(c, m).opcoes == pytest.approx(precificar(COE("t", 1.5, [t]), m).opcoes, abs=1e-7)


@pytest.mark.parametrize("sk,cv", [(0., 0.), (-.15, .1)])
@pytest.mark.parametrize("chave", [k for k in CATALOGO if k not in ("credito",)])
def test_formula_contra_simulacao(chave, sk, cv):
    m = plano(sk=sk, cv=cv); c = montar(chave, 2.); a, q = precificar(c, m), precificar(c, m, MC)
    tol = 4 * np.hypot(q.erro, a.erro) + (.0 if sk == 0 else .10)        # folga do passo de Euler na vol local
    assert abs(a.valor - q.valor) < tol


def test_asiatica_diaria_contra_turnbull_wakeman():
    c = COE("a", 1., [Asiatica("a", 1, "C", 100., tuple(np.arange(1, 253) / 252))]); q = precificar(c, plano(), Config(n=40_000))
    assert abs(q.valor - f.asiatica_tw("C", 100, 100, 1, .14, .09, .2)) < 4 * q.erro + .03


def test_cdi_digital_sem_arbitragem():
    a = ativo_cdi(.015, 1., .1); m = Mercado(Curva.plana(.0645), Curva.plana(.0645), [a])
    p, c = (precificar(COE("d", 1., [Digital("d", 1, x, 106.67, 1.)]), m).valor for x in "PC")
    assert p + c == pytest.approx(np.exp(-.0645)) and precificar(COE("v", 1., [Vanilla("v", 1, "C", 1e-9, 1.)]), m).valor == pytest.approx(100, abs=1e-6)


def test_cdi_digital_contra_taxa_curta_simulada():
    """Ho-Lee simulado, com desconto e índice na mesma trajetória."""
    s, T, r = .02, 2., .07; rng = np.random.default_rng(1); n, k = 200_000, 200; dt = T / k
    x = np.zeros(n); I = np.zeros(n)
    for i in range(k):
        dx = s * np.sqrt(dt) * rng.standard_normal(n); I += (x + dx / 2) * dt; x += dx
    I += r * T + s * s * T ** 3 / 6; K = 100 * 1.07 ** T
    mc = np.mean(np.exp(-I) * (100 * np.exp(I) < K)); m = Mercado(Curva.plana(r), Curva.plana(r), [ativo_cdi(s, T)])
    assert precificar(COE("d", T, [Digital("d", 1, "P", K, T)]), m).valor == pytest.approx(mc, abs=.005)


def test_autocall_um_periodo_e_digital():
    m = plano(); a = precificar(COE("a", 1., [Autocall("a", 1, (1.,), (100.,), (10.,))]), m, MC); d = precificar(montar("digital", 1., cupom=10), m)
    assert abs(a.valor - d.valor) < 4 * a.erro


def _cesta(rho):
    v = Volatilidade.plana(.25); q = Curva.plana(.02)
    return Mercado(Curva.plana(.1), Curva.plana(.1), [Ativo("A", v, q), Ativo("B", v, q)], [[1, rho], [rho, 1]])


def test_worst_of_correlacao():
    c = replace_cesta(montar("capital_protegido", 1.), "pior"); v = [precificar(c, _cesta(r), Config()).valor for r in (0., .5, .999999)]
    uno = precificar(montar("capital_protegido", 1.), _cesta(0.)).valor
    assert v[0] < v[1] < v[2] and v[2] == pytest.approx(uno, abs=.25)


def replace_cesta(c, k): c.cesta = k; return c


def test_pior_mais_melhor():
    """max(A,B) + min(A,B) = A + B também vale para digitais em soma de indicadores."""
    m = _cesta(.3); d = lambda k: precificar(COE("d", 1., [Digital("d", 1, "C", 100., 1.)], k), m, Config())
    p, b, u = d("pior"), d("melhor"), precificar(COE("d", 1., [Digital("d", 1, "C", 100., 1.)]), m)
    assert abs(p.valor + b.valor - 2 * u.valor) < 4 * (p.erro + b.erro)


def test_credito_sem_risco_e_monotono():
    m = plano(); v = [precificar(montar("credito", 3., cds=c), m).valor for c in (0, 2, 5)]
    assert v[0] == pytest.approx(100 * 1.15 ** 3 * np.exp(-.45)) and v[0] > v[1] > v[2]


def test_curvas():
    c = Curva.pontos([1, 2], [.10, .12], "252")
    assert c.df(1.) == pytest.approx(1 / 1.1) and c.df(2.) == pytest.approx(1 / 1.12 ** 2) and c.df(1.5) == pytest.approx((1 / 1.1 / 1.12 ** 2) ** .5)
    with pytest.raises(ValueError): Curva.pontos([2, 1], [.1, .1])


def test_mtm_no_vencimento_e_payoff():
    c = montar("call_spread", 2.); assert mtm_grade(c, plano(), [2.], [80., 110., 150.])[0] == pytest.approx([100, 110, 127.5])


def test_resolver_e_margem():
    x = resolver("call_spread", 2., 5., "part", plano(), Config()); assert 100 - precificar(montar("call_spread", 2., part=x), plano()).valor == pytest.approx(5, abs=1e-4)
    with pytest.raises(ValueError): resolver("call_spread", 2., 60., "part", plano(), Config())


def test_delta_hedge():
    c = montar("capital_protegido", 1.); h = {v: delta_hedge(c, plano(), v, n=2000)["pnl"] for v in (.15, .2, .3)}
    assert abs(h[.2].mean()) < .05 and h[.15].mean() > .5 and h[.3].mean() < -.5


def test_epe_igual_ao_premio():
    c = montar("call_spread", 2.); e = perfil(c, plano()); assert e["EPE"] == pytest.approx(precificar(c, plano()).opcoes, rel=.01) and e["ENE"] == 0


def test_investidor():
    i = analisar(COE("cx", 2., [Caixa("c", 1, 2., 100 * np.exp(.28))]), plano(), .1)
    assert i["liquido"][0] == pytest.approx(i["cdi_liquido"]) and [aliquota(x) for x in (.4, .9, 1.9, 2.)] == [.225, .2, .175, .15]
