### Princípio

O preço do produto é o preço dos hedges mais os custos (aula 5). O COE é uma soma de pernas, e a margem bruta é o que falta para 100% do nominal.

$$\text{margem} = 100 - \underbrace{PV_{FTP}(\text{caixa})}_{\text{capital protegido}} - \underbrace{PV_{DI}(\text{opções})}_{\text{payoff}} - \text{custos}$$

A parcela de caixa desconta pela curva de captação do emissor (a "taxa aplicação" da planilha) e as opções pelo DI. No autocall, o principal é descontado na data em que volta ao investidor.

### Modelos

| Item | Tratamento |
|---|---|
| Vanilla e câmbio | Black-Scholes generalizado, igual a Garman-Kohlhagen com o cupom cambial como renda |
| Digital | Fórmula fechada, ou derivada do preço em relação ao strike quando há smile |
| Barreira no vencimento | Combinação exata de vanillas e digitais |
| Barreira contínua | Reiner-Rubinstein com vol constante, simulação com ponte browniana nos demais casos |
| Quanto | Carrego igual a juro externo menos renda menos ρ σ_ativo σ_câmbio, com câmbio em reais por moeda estrangeira |
| IPCA | Índice lognormal com o juro real no papel de renda |
| CDI | Taxa curta gaussiana, em que o fator acumulado é lognormal sob a medida a termo |
| Crédito | Intensidade constante, igual a spread dividido por (1 − recuperação) |
| Payoff livre | Réplica estática por calls e digitais |
| Asiática, cliquet, autocall, phoenix e cestas | Monte Carlo antitético, com Cholesky entre ativos |
| Smile | σ(k,T) = atm + skew·u + convexidade·u², com k = ln(K/F) saturado em 3 desvios. A simulação usa a vol local de Dupire da mesma superfície |

### Custos

Seguem a aula 5, com FEPF, acréscimo de CVA e FPR do material. CVA é EPE descontada × spread × prazo. O hedge dinâmico cobra capital de mercado e giro sobre a exposição delta inicial.

### Limites

- As tabelas de FEPF e CVA são as do curso. O regime prudencial atual precisa ser refletido antes de uso em capital regulatório.
- Taxas são determinísticas, exceto na digital de CDI. A correlação entre juros e ativo não entra.
- A vol local reproduz as vanillas de hoje, mas achata o smile futuro, o que tende a afetar cliquet e autocall.
- Em cestas, a ponte browniana só vale para barreira de baixa no pior ativo ou de alta no melhor. Na média, a barreira contínua é observada mensalmente.
- Em quanto, um único câmbio e uma única correlação por ativo.
