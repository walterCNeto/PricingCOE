"""Entrada de dados, com leitura da planilha do curso e calibragem histórica."""
import datetime as dt
import numpy as np
import pandas as pd
from .mercado import Curva, Volatilidade


def ler_simulador(arquivo, data_base=dt.date(2018, 4, 30)):
    """Lê a aba SupVol_Curvas do Simulador_v22 e devolve (DI, cupom cambial, superfície USD/BRL).

    Usa bid e ask originais por coluna. As colunas de apoio N:R da aba não são usadas.
    """
    from openpyxl import load_workbook
    ws = load_workbook(arquivo, data_only=True, read_only=True)["SupVol_Curvas"]
    di, cc, sv = [], [], []
    for r in ws.iter_rows(min_row=4, max_row=140, max_col=11, values_only=True):
        a = r[0]
        if isinstance(a, dt.datetime) and all(isinstance(x, (int, float)) for x in r[1:11]):
            sv.append([(a.date() - data_base).days / 365] + [(r[i] + r[i + 1]) / 200 for i in (1, 3, 5, 7, 9)])
        c, v, d = r[2], r[3], r[4]
        if isinstance(c, str) and isinstance(d, dt.datetime) and isinstance(v, (int, float)):
            (di if c.startswith("OD") else cc if c.startswith("GD") else []).append(((d.date() - data_base).days / 365, v / 100))
    s = np.array(sorted(sv)); s = s[s[:, 0] > 0]
    if not len(s) or not di or not cc:
        raise ValueError("Não encontrei curvas e volatilidades na aba SupVol_Curvas.")
    f = lambda x, b: Curva.pontos(*zip(*sorted(p for p in x if p[0] > 0)), b)
    return f(di, "252"), f(cc, "linear360"), Volatilidade.de_deltas(s[:, 0], s[:, 1], s[:, 2], s[:, 3], s[:, 4], s[:, 5])


def historico(precos: pd.DataFrame, janela=252):
    """Vol anualizada e correlação dos log-retornos diários, só com datas comuns."""
    p = precos.apply(pd.to_numeric, errors="coerce").dropna()
    if len(p) < 21 or (p <= 0).any().any():
        raise ValueError("São necessários ao menos 21 preços positivos em datas comuns.")
    x = np.log(p).diff().dropna().tail(janela)
    return x.std() * np.sqrt(252), x.corr()
