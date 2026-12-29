"""Casos do material do curso, usados como predefinições no aplicativo e como testes.

Taxas em base contínua, como na planilha. Quando o material não traz um parâmetro,
o campo `nota` informa a premissa assumida.
"""
CASOS = {
    "Bradesco, alta do Ibovespa 24m (Prova 2)": dict(
        chave="call_spread", T=2.0, cesta="unico", params=dict(piso=100, part=100, k=100, teto=27.5), di=14.0, ftp=15.0,
        ativos=[dict(nome="Ibovespa", classe="acoes", vol=20.0, renda=5.0)],
        nota="Parâmetros da planilha da Prova 2, com DI de 14% e captação de 15%."),
    "Bradesco com o DI da planilha do Citi": dict(
        chave="call_spread", T=2.0, cesta="unico", params=dict(piso=100, part=100, k=100, teto=27.5), di=9.45, ftp=9.9225,
        ativos=[dict(nome="Ibovespa", classe="acoes", vol=20.0, renda=5.0)],
        nota="Mesma emissão (28/04/2017), com as taxas que a planilha do Citi usa para a mesma data. O dividendo de 5% foi mantido como premissa."),
    "Citi, straddle de dólar com knock-out": dict(
        chave="straddle_ko", T=1.5, cesta="unico", params=dict(piso=100, part=125, k=100, hs=122.5, hi=87, cont=0), di=9.45, ftp=9.9225,
        ativos=[dict(nome="USD/BRL", classe="cambio", vol=14.5, renda=2.3)],
        nota="Barreiras observadas só no vencimento, como descreve o DIE. A lâmina previa participação de 125% a 155%."),
    "PIMCO Income em quanto": dict(
        chave="capital_protegido", T=3.0, cesta="unico", params=dict(piso=100, part=400, k=100), di=8.2, ftp=8.2,
        ativos=[dict(nome="PIMCO GIS Income", classe="outros", vol=2.0, renda=2.0, quanto=True, taxa_ext=4.0, rho_fx=0.8, vol_fx=17.0)],
        nota="Aba Quanto da planilha. A correlação de +0,8 vem de lá, e o histórico da outra planilha aponta cerca de -0,2."),
    "Morgan Stanley, autocall worst-of": dict(
        chave="autocall", T=2.0, cesta="pior", params=dict(cupom=10.5, freq=2, gat=100, degrau=0, prot=1, ki=50, cont=1), di=9.45, ftp=9.9225,
        ativos=[dict(nome=n, classe="acoes", vol=v, renda=q, quanto=True, taxa_ext=1.3, rho_fx=-0.2, vol_fx=15.0)
                for n, v, q in (("AAPL", 22.0, 1.5), ("NFLX", 35.0, 0.0), ("TSLA", 40.0, 0.0), ("IBM", 18.0, 3.5))], corr=0.35,
        nota="Estrutura e cupons do DIE. Vols, dividendos e correlações são premissas ilustrativas, pois o material não as traz."),
    "Itaú, IPCA Max 2023": dict(
        chave="ipca_max", T=4.94, cesta="unico", params=dict(fixo=44.6, part=210), di=9.0, ftp=9.0,
        ativos=[dict(nome="IPCA", classe="juros", vol=1.5, renda=4.8)],
        nota="Estrutura da lâmina de 07/06/2018. DI, juro real e vol do índice são premissas ilustrativas."),
    "Aula 2, reverse convertible": dict(
        chave="reverse", T=5.0, cesta="unico", params=dict(cupom=6.5, freq=1, ki=50, cont=1), di=3.65, ftp=3.65,
        ativos=[dict(nome="Índice", classe="acoes", vol=29.4, renda=2.0)],
        nota="Taxa implícita no caixa de 83,3% do slide. A vol foi ajustada para a put valer os 14,7% do slide, com dividendo de 2% assumido."),
}
