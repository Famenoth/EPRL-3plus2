# Varredura de robustez em gamma — Seção 8

Valores: gamma = 0.1, 0.5, 1.0, 2.5; ramos de paridade 0 e 1; j_S=20; j_L=rho*j_S.

## Tolerâncias efetivamente usadas nos dados preservados

Os oito conjuntos (quatro valores de gamma × dois ramos) foram executados com os mesmos critérios: (i) busca das raízes do sistema quadrático projetado: resíduo euclidiano < 1e-8 (`leading_roots`); (ii) levantamento/refinamento no sistema completo: norma infinita do gradiente < 2e-14, tolerância absoluta do solver original; (iii) os rastreamentos globais anteriores usaram tolerância absoluta < 2e-12. Os resíduos individuais dos 64 levantamentos (quatro raízes × quatro gammas × dois ramos, incluindo os dois sinais de mu) estão em `gamma_scan_all_64_lifts_historical.csv`.

**Importante:** os CSVs preservam a execução histórica com tolerâncias absolutas. O solver foi corrigido nesta revisão para usar `||grad||_inf <= atol + rtol*max(1,||grad_0||_inf)`, com `rtol=1e-12` e `atol=1e-14` por padrão. Os dados históricos não foram rotulados retroativamente como se tivessem usado o novo critério; uma repetição completa da varredura sob o critério relativo deve ser feita antes de substituir os números no artigo.

## Continuação

A afirmação de quatro estados distintos até rho=0.91 tem uma exceção: para gamma=0.1 abaixo do limiar, no ramo 0, duas trajetórias complexas do rastreador terminaram numericamente no mesmo estado. Não se decide se houve colisão genuína ou troca de solução pelo Newton; questão em aberto.
