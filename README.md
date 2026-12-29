# Pricing COE

Precificador geral de Certificados de Operações Estruturadas, construído a partir do curso de Engenharia de Produtos (FGV-EESP, prof. Flávio Henn Ferreira).

O COE é tratado como uma soma de pernas, com caixa descontado pela captação do emissor e opções descontadas pelo DI. O aplicativo decompõe o preço, apura custos e margem, resolve o parâmetro que entrega a margem desejada e mostra riscos, MtM, visão do investidor, delta hedge e exposição de contraparte.

## Execução

```powershell
pip install -r requirements.txt
streamlit run app.py
python -m pytest -q tests
```

## Uso em código

```python
from coe import *

ibov = Ativo("Ibovespa", Volatilidade.plana(0.20), Curva.plana(0.05))
m = Mercado(di=Curva.plana(0.14), captacao=Curva.plana(0.15), ativos=[ibov])

nota = montar("call_spread", 2.0, part=100, teto=27.5)
print(precificar(nota, m).valor)                          # 84,859

part = resolver("call_spread", 2.0, 5.0, "part", m, Config())   # participação para margem bruta de 5%

# estrutura inédita, montada perna a perna
propria = COE("Minha nota", 2.0, [
    Caixa("Caixa", 1, 2.0, 95.0),
    Vanilla("Call", 1.2, "C", 100.0, 2.0),
    Barreira("Put KI", -0.5, "P", 100.0, 60.0, 2.0, "in", "down", "continua"),
])
print(precificar(propria, m).valor)
```

## Organização

| Arquivo | Conteúdo |
|---|---|
| `coe/mercado.py` | curvas, superfície de vol, ativos, quanto, correlação |
| `coe/formulas.py` | fórmulas fechadas |
| `coe/pernas.py` | pernas elementares, com fluxos simulados e fórmula fechada |
| `coe/motor.py` | Monte Carlo, precificação, sensibilidades, MtM |
| `coe/estruturas.py` | catálogo de estruturas e resolvedor. Uma estrutura registrada aqui aparece sozinha no aplicativo |
| `coe/custos.py` | custos, capital, CVA e FVA |
| `coe/exposicao.py`, `coe/hedge.py`, `coe/investidor.py` | contraparte, delta hedge, visão do cliente |
| `coe/dados.py` | leitura do Simulador_v22 e estimação histórica |
| `coe/casos.py` | casos do curso |
| `METODOLOGIA.md` | modelos e limites, também exibidos no aplicativo |

O material do curso, os DIEs e as cotações Bloomberg das planilhas não estão no repositório.
