# Relatório de auditoria científica — EPRL Lorentziano (3+2)

## 1. Parecer executivo

O manuscrito tem um núcleo científico consistente e reproduzível: a reconstrução da família geométrica, a construção dos dois pontos críticos reais, a estacionariedade no ramo saturado, a relação de fase com a soma de Regge e a continuação holomorfa foram verificadas numericamente de forma independente nesta rodada. A parte local de Lyapunov–Schmidt também produz quatro raízes reduzidas e quatro levantamentos convergentes ao sistema completo.

A contribuição deve ser apresentada como um estudo explícito e controlado de uma família simétrica da amplitude EPRL, não como uma nova demonstração geral da estrutura assintótica EPRL. A relação entre a diferença de fase e Regge é conhecida em geral; o valor do trabalho está na reconstrução fechada da família, nos limiares explícitos e na análise local dos modos suaves.

**Recomendação:** o manuscrito revisado está próximo de uma versão submetível como artigo técnico, desde que mantenha a distinção entre resultados analíticos e numéricos, use o suplemento deste pacote e não reivindique coeficientes de thimble ou uma classificação rigorosa da singularidade. A análise de simetria deve permanecer qualificada como semilinear e suplementar.

## 2. Verificações reproduzidas

### 2.1 Geometria, referenciais e fechamento

`reconstruct_lorentz_frames.py` foi executado com sucesso.

- erro máximo de ortonormalidade dos referenciais: `1.06e-15`;
- erro máximo da indução spinorial das transformações de Lorentz: `8.80e-16`;
- resíduo máximo de fechamento ponderado: `9.44e-12`;
- resíduo máximo de alinhamento projetivo: `7.18e-16`;
- sinais temporais das normais exteriores: `s=(+,+,+,-,-)`;
- os sinais spinoriais usados no manuscrito coincidem com a previsão analítica
  `epsilon=-s`;
- em todas as dez faces, a identidade de projeção da normal exterior, a forma
  fechada de `M_ab` e o autovalor previsto foram verificados; resíduo máximo
  na reconstrução cartesiana: `2.77e-15`.

A demonstração foi incorporada como Proposição `prop:signed-regge`. Ela usa
coordenadas baricêntricas para fixar o sinal da projeção da normal exterior,
transporta os raios nulos dos espinores para um referencial comum e deduz a
seleção do ramo espectral. A conclusão é condicional às convenções explícitas
de orientação exterior, à escolha futura de `N_a` e ao alinhamento crítico;
não é apresentada como um teorema independente dessas hipóteses.

### 2.2 Estacionariedade completa

`check_full_eprl_stationarity.py` foi executado nos 44 componentes da carta holomorfa, usando diferenças finitas centradas para auditar o gradiente.

- máximo do gradiente no passo interno `2e-4`: `3.41e-11`;
- `Re(S) = 4.69e-14`;
- `Im(S) = -58.7046898517`;
- alinhamento de grupo máximo: `7.18e-16`;
- alinhamento de saturação máximo: `6.17e-16`.

A Hessiana independente por diferenciação automática reproduz, em `(jS,jL,gamma)=(20,19,0.7)`, os dois pontos:

| ramo | sigma_min | sigma_max | condição |
|---|---:|---:|---:|
| 0 | 0.912595 | 146.707238 | 160.758 |
| 1 | 1.091555 | 114.083704 | 104.515 |

A assimetria relativa da Hessiana é da ordem de `1e-16`.

### 2.3 Varredura da fase de Regge

`regge_phase_sweep.py` reproduziu as 80 configurações:

- falhas: `0`;
- casos com sinal invertido: `0`;
- maior discrepância assinada módulo `2 pi`: `8.86e-10` rad.

A afirmação analítica da diferença de fase e a identificação geométrica do
sinal são derivadas no manuscrito. A varredura também testa, face a face, a
projeção das normais, a matriz hermitiana `M_ab` e o autovetor selecionado:
`epsilon=-s` coincidiu em todas as 80 configurações, e o maior resíduo dessas
verificações foi `2.47e-11`. A discrepância da soma assinada de Regge permanece
`8.86e-10` rad.

### 2.4 Tabela da Hessiana

A rotina `hessian_scan.py` enviada originalmente executa apenas o ponto de validação `(20,19,0.7)`; ela não gera, por si só, a tabela de seis valores de `rho` com `jS=10^4`. Foi acrescentado `scan_hessian_table.py`, que chama a função `analyse` nos seis pontos e reproduz os valores da Tabela `tab:hess` do manuscrito, incluindo os dois ramos.

A tabela foi reproduzida com diferenças inferiores ao arredondamento exibido no artigo. O menor valor singular diminui perto de ambas as extremidades; isso não prova não-degenerescência em todo o intervalo.

### 2.5 Continuação holomorfa

`complex_continuation.py` foi executado para as duas sementes lorentzianas relacionadas por paridade em `rho = 0.92795, 0.9275, 0.927, 0.926, 0.925`. Os resíduos do gradiente ficaram entre aproximadamente `1e-14` e `2.5e-13`; os defeitos de realidade e as partes reais da ação reproduzem a tabela do manuscrito. Em `rho=0.925`, por exemplo:

- trajetória iniciada no ramo 0: defeito de realidade `0.6146`, `Re(S)=-0.0476529`;
- trajetória iniciada no ramo 1: defeito de realidade `0.4052`, `Re(S)=-0.0476529`.

A comparação das matrizes de grupo em `rho=0.92796` mostra que as duas trajetórias convergem para o mesmo ponto crítico complexo. Isso não significa que esse seja o único ponto complexo abaixo do limiar: o levantamento independente das raízes LS em `mu=-7.3e-7` encontra dois pontos complexos distintos, com `Re(S)≈-1.8447e-7` e `+1.8447e-7`. O ponto de parte real negativa é o seguido por `complex_continuation.py`; o ponto de parte real positiva não é alcançado pelas duas sementes dessa rotina. A continuação rastreia as trajetórias iniciadas, não enumera o conjunto crítico completo. Nenhum desses resultados determina se os pontos contribuem à integral original.

### 2.6 Redução de Lyapunov–Schmidt e levantamento

A implementação foi reexecutada para os dois sinais de `mu`, com 4000 inícios aleatórios de Newton no sistema reduzido, no ramo 0. Em ambos os lados foram encontradas quatro raízes e todas foram elevadas ao sistema completo, com resíduos entre `1.1e-14` e `1.8e-14`.

No ponto limite calculado:

- os dois menores valores singulares são `3.78e-8` e `6.24e-9` na carta do ramo 0;
- `Q^T Q = I_2` até arredondamento;
- razão máximo misto/diagonal do tensor cúbico: `3.24e-7`;
- coeficientes `K_i` reproduzidos: `114.279779 - 9.351482 i` e `114.279763 + 9.351411 i`.

O núcleo bidimensional é uma inferência numérica em dupla precisão: o terceiro valor singular está separado por cerca de oito ordens de grandeza, mas os dois valores pequenos não são zeros certificados. A função complementar `y(s,mu)` não é resolvida numericamente; sua eliminação é formal, via teorema da função implícita.

### 2.7 Acompanhamento das quatro soluções

A versão mais recente enviada, `ls_bifurcation(4)`, havia substituído a continuação geométrica por passos uniformes de `0.001` e removido o teste de distinção entre as soluções. Isso enfraquecia o acompanhamento perto do limiar. O pacote usa a versão com passos geométricos proporcionais à distância ao limiar, retrocesso em caso de falha e teste de separação entre estados. A escala de raiz quadrada usada para escolher os passos pertence ao comportamento numérico dos ramos no subespaço suave bidimensional; não é uma classificação da singularidade como dobra genérica unidimensional.

Com essa implementação, as quatro soluções do ramo 0 foram acompanhadas:

- para `mu>0`, até `rho=0.95`, todas distintas;
- para `mu<0`, até `rho=0.91`, todas distintas.

Em `rho=0.91`, duas soluções são reais no ciclo, unitárias e têm `Re(S)≈0`; as outras duas são complexas, com `Re(S)≈+0.725` e `-1.240`. Isso corrige a versão anterior do texto, que afirmava que apenas uma solução real unitária persistia até `rho=0.91` e que as demais perdiam a trilha. A versão geométrica acompanha as quatro.

As cartas projetivas dos dois ramos de paridade usam pivôs diferentes; comparar diretamente os vetores afins `zc,wc` entre cartas não é válido. Após parear as raízes, as matrizes de grupo dos levantamentos concordam entre as cartas dentro de aproximadamente `1e-12`.

## 3. Auditoria de simetria

Os testes de transporte em base comum reproduziram:

- `D(c)≈I_2` para `c=(012)`;
- fatores matriciais `D(s01)≈D(s02)≈D(s12)≈-I_2`;
- covariância da Hessiana entre `3.4e-11` e `4.6e-11`;
- preservação do núcleo entre `3.3e-11` e `6.8e-11`;
- relações `s^2=1` no jacobiano de 44 coordenadas com resíduos entre `1.85e-10` e `2.17e-10`.

As transposições são anti-lineares e trocam `gamma` com `-gamma`. Portanto, a leitura correta é a de intertwiners semilineares entre dois setores, não uma representação linear de `S3` em um único setor fixo. Os fatores matriciais lembram `sgn⊕sgn`, mas essa notação não deve ser usada sem essa qualificação. A palavra `(s01 s12)^3` consta do relatório fornecido, mas não foi reexecutada nesta rodada; a rotina `transposition_canonical_chart_test.py` também não foi validada nesta rodada.

## 4. Correções incorporadas ao manuscrito e ao código

1. Corrigida a demonstração do parceiro de paridade: a relação entre os vetores projetivos agora é derivada explicitamente de `E1`, incluindo os fatores `r_a`, `r_b` e as fases.
2. Qualificada a identidade da fase quanto à escolha local dos ramos dos logaritmos e aos spins EPRL admissíveis.
3. O resumo agora atribui as quatro raízes ao sistema quadrático dominante e declara que sua elevação ao sistema completo é numérica.
4. Corrigida a descrição do acompanhamento abaixo do limiar: duas soluções reais unitárias persistem até `rho=0.91`, juntamente com duas soluções complexas.
5. Incluída a observação semilinear de simetria, sem convertê-la em uma regra de seleção linear para o setor de `gamma` fixo.
6. Corrigido `reproduce_section6.py`: o parâmetro negativo é enviado como `--mu=-...`, evitando erro de parsing do `argparse`.
7. O fluxo integrado usa a versão com continuação geométrica e verificação de separação, em vez da regressão da versão mais recente `ls_bifurcation(4)`. A documentação do código agora explicita que `complex_continuation.py` acompanha somente as trajetórias iniciadas nas duas sementes reais e não procura todas as selas complexas.
8. Adicionado `scan_hessian_table.py`, que reproduz a tabela de Hessiana de seis pontos.
9. Substituído o README anterior, que mencionava nomes de manuscrito e scripts ausentes do pacote.
10. Corrigida a interpretação conjunta das Seções 6–8: a Seção 6 registra dois modos suaves e não classifica uma dobra unidimensional; a Seção 7 afirma que as duas sementes de Newton selecionam o mesmo membro complexo, com `Re(S_C)<0`; a Seção 8 identifica independentemente o segundo membro complexo, com `Re(S_C)>0`, pelo levantamento das raízes da redução de dois modos. A legenda da Figura 2 agora diz “critical threshold”, não “fold”.

## 5. Limitações que permanecem

- A dimensão exata do núcleo não foi provada analiticamente nem certificada por aritmética intervalar.
- A classificação da singularidade local não foi estabelecida por um teorema; o ajuste é numérico.
- A busca multistart de 4000 sementes não prova que não existam outras raízes do sistema reduzido, e a busca não é global nas 44 variáveis.
- A função complementar da redução LS não é resolvida explicitamente.
- A simetria semilinear não explica a degenerescência de dois modos nem a supressão dos termos cúbicos mistos.
- Não foram calculados ciclos descendentes nem números de interseção de Lefschetz.
- Os resultados são para `gamma=0.7` e `jS=20` na parte local; a generalidade em parâmetros não foi estabelecida.

## 6. Recomendação final

A versão revisada é substancialmente mais sólida que uma apresentação puramente formal: as afirmações centrais possuem cadeia numérica reproduzível e as limitações estão mais claras. O ponto forte é a análise explícita da família `(3+2)` e a evidência de quatro soluções locais perto do limiar. O ponto fraco permanece ser a natureza numérica da bifurcação: não se deve afirmar prova de dimensão do núcleo, exaustividade de selas, estrutura protegida por simetria ou contribuição de thimbles.

**Parecer:** favorável à preparação para submissão após leitura final do autor e escolha de revista, com a versão e o suplemento deste pacote. Não recomendo restaurar afirmações mais fortes de simetria ou de contribuição de Lefschetz sem novos resultados.

---

## Addendum de reprodutibilidade — 8 de dezembro de 2026

Esta rodada sincronizou `paper/Manuscrito_EPRL_revisado.tex` com o manuscrito mais recente recebido em 08/12/2026, em vez de manter a versão anterior de 30/11. O PDF foi recompilado a partir do fonte sincronizado. Foram corrigidos os artefatos de Markdown no título de Perspectivas, os incrementos duplicados do contador de equações antes das tags E1–E3, a frase inadequada sobre o sinal do determinante, a grafia de “baricêntricas”, a referência bibliográfica de Barrett et al. (2011) e as caixas de links do `hyperref`.

### Decisão sobre tolerância

Não se adotou `atol=1e-15`: em dupla precisão, o Newton estagna com resíduos de ordem `1e-14`. O procedimento agora é explícito: a continuação usa o critério misto padrão (`rtol=1e-12`, `atol=1e-14`) e, quando a análise é feita em `rho_L`, `ls_bifurcation.py` aplica um polimento final estritamente absoluto (`rtol=0`, `atol=2e-14`).

No mesmo ramo, carta, parâmetros e caminho de continuação (`jS=20`, `gamma=0.7`, ramo 0), o critério misto produziu `sigma44=1.46e-7`, `sigma43=2.68e-7`, `sigma42/sigma43=3.81e6` e razão cúbica mista `4.21e-6`. O polimento final produziu `sigma44=2.52e-8`, `sigma43=4.77e-8`, `sigma42/sigma43=2.14e7` e razão cúbica mista `8.05e-7`. Assim, o gap observado varia de cerca de 6.6 a 7.3 ordens de grandeza entre essas duas execuções; dados históricos com outros caminhos e tolerâncias podem chegar perto de oito ordens. O manuscrito foi ajustado para não tratar um único conjunto de números como invariável. Os detalhes estão em `results/solver_tolerance_comparison.json`.

### Dados e drivers acrescentados

- `results/complex_continuation_results.csv`: 22 pontos de continuação, duas trajetórias, com dados que sustentam os coeficientes aproximados 11.06, 7.47 e 296.
- `code/generate_complex_continuation_results.py`: regenera o CSV acima.
- `results/parity_hessian_scan.csv`: 90 pontos do parceiro de paridade; reproduz 5.276, 5.250 e 5.247 nos pontos citados.
- `code/parity_hessian_scan.py`: regenera a varredura e registra resíduos e tolerâncias.
- `code/run_gamma_scan.py`: driver da varredura em `gamma`, para os dois ramos e os dois sinais de `mu`; grava os resultados novos em `results/gamma_scan/recomputed/` sem sobrescrever os CSVs históricos.

### Limpeza e estado do pacote

Foram removidos os `.aux`, `.log`, `.out`, `__pycache__`, `archive_uploaded_versions/` e cópias de scripts com sufixos `(1)`, `(2)`, `(6)` e `(7)` que eram byte a byte idênticas às versões canônicas. Os testes exploratórios únicos de simetria foram preservados e continuam separados da cadeia central. Os arquivos de resumo históricos receberam metadados explícitos de tolerância.

### Limites mantidos

O polimento não certifica um núcleo exato de dimensão dois. Permanecem válidas as limitações já registradas: não há aritmética intervalar, a função complementar da redução LS não é resolvida, multistart não prova exaustividade, e nenhum número de interseção de Lefschetz foi calculado. Os pontos unitários abaixo do limiar ainda não foram reconstruídos como geometrias simpliciais euclidianas.
