# Auditoria final da representação de S3 no núcleo EPRL (3+2)

## Escopo e convenções

Ponto crítico: ramo `branch=1`, `rho_L = sqrt(31)/6 = 0.9279607271383369`, `jS=20`, `gamma=0.7`. O núcleo tem dimensão complexa 2 e foi normalizado bilinearmente, `Q^T Q = I`.

A dificuldade central era comparar transformações que permutam vértices sem destruir a orientação dos slots de aresta nem misturar cartas projetivas diferentes. A solução implementada foi **transportar a lista ordenada de arestas junto com a permutação**: um slot associado a `(a,b)` passa a `(p(a),p(b))`, sem ordenar novamente o par no meio da composição. Ao final de uma palavra que representa a identidade, a lista retorna exatamente à orientação inicial. Isso evita postular uma regra ad hoc `z <-> w` para uma aresta isolada.

As rotações/reflexões locais foram reconstruídas diretamente a partir dos normais intrínsecos. Para cada tetraedro `a`, a matriz ortogonal local é obtida pelo problema de Procrustes que leva simultaneamente os quatro normais `n_ab` aos normais `n_{p(a)p(b)}`. A fatoração Pin separa a reflexão fixa `P=diag(1,-1,1)` da rotação levantada a SU(2). Essa construção é coerente sob composição das permutações; as leis de composição dos mapas locais têm resíduos da ordem de `1e-15`.

Para transportar cada alvo à mesma identificação de vértices e referenciais, usamos

\[
\widehat G_a=U_4^{-1}G'_{p(a)}U_a,\qquad
\widehat{\widetilde G}_a=U_a^{-1}\widetilde G'_{p(a)}U_4,
\]

\[
\widehat z_{ab}\sim U_4^{-1}z'_{p(a)p(b)},\qquad
\widehat w_{ab}\sim w'_{p(a)p(b)}U_4.
\]

As duas últimas relações são normalizadas novamente nos pivôs originais. O jacobiano dessa mudança inclui a derivada da razão projetiva, não apenas uma permutação de slots. Para permutações ímpares, a transformação é anti-linear e troca `gamma` por `-gamma`; por isso a lei de composição correta é semilinear, `D_2 conjugate(D_1)`.

## Matrizes efetivas na base comum

Na identificação comum descrita acima, as três transposições são numericamente

\[
D(s_{01})= -I_2+O(10^{-11}),\qquad
D(s_{02})= -I_2+O(10^{-11}),\qquad
D(s_{12})= -I_2+O(10^{-11}).
\]

Mais explicitamente, as partes diagonais são:

| Gerador | `D_11` | `D_22` | resíduo de preservação do núcleo |
|---|---:|---:|---:|
| `(01)` | `-1 - 7.64e-13 i` | `-1 + 7.64e-13 i` | `3.27e-11` |
| `(02)` | `-1 + 1.495e-11 i` | `-1 + 9.344e-12 i` | `6.37e-11` |
| `(12)` | `-1 + 1.418e-11 i` | `-1 - 7.420e-13 i` | `6.81e-11` |

Os elementos fora da diagonal são inferiores a `2e-18` em módulo. Os resíduos relativos de covariância da Hessiana são, respectivamente, `3.72e-11`, `3.43e-11` e `4.55e-11`. Os resíduos dos gradientes transformados são `1.10e-14`, `1.29e-14` e `1.41e-14`.

O ciclo `c=(012)`, calculado na mesma identificação de referenciais e cartas, dá

\[
D(c)=I_2+O(10^{-11}),
\]

com resíduo de preservação do núcleo `5.50e-11`, covariância relativa da Hessiana `4.76e-11` e resíduo `||D(c)^3-I||=4.27e-11`.

## Relações de grupo

As matrizes efetivas satisfazem numericamente:

\[
\begin{aligned}
\|D(s_{01})^2-I\|&=4.59\times10^{-12},\\
\|D(s_{02})^2-I\|&=3.99\times10^{-11},\\
\|D(s_{12})^2-I\|&=3.05\times10^{-11},\\
\|D(s_{01})D(s_{12})-D(c)\|&=2.18\times10^{-11},\\
\|[D(s_{01})D(s_{12})]^3-I\|&=4.18\times10^{-11}.
\end{aligned}
\]

Também foram testadas as relações conjugadas `s01 s12 s01 = s02` e `s12 s01 s12 = s02`, com resíduos `1.18e-11` e `1.62e-11`.

A composição foi verificada também no espaço completo de 44 coordenadas, sem restringir previamente ao núcleo:

| Palavra | `||J_word-I_44||` | preservação do núcleo | covariância da Hessiana |
|---|---:|---:|---:|
| `(01)^2` | `1.85e-10` | `5.23e-11` | `4.11e-11` |
| `(02)^2` | `1.88e-10` | `5.29e-11` | `3.62e-11` |
| `(12)^2` | `2.17e-10` | `7.09e-11` | `4.44e-11` |
| `((01)(12))^3` | `4.65e-10` | `1.19e-10` | `1.03e-10` |

Na palavra de seis reflexões, os lifts spinoriais fecham com o elemento central `-I` nos vértices `0,1,2` e `+I` nos vértices `3,4`. Isso é a ambiguidade central esperada do levantamento Pin/Spin; os espinores projetivos retornam às cartas iniciais e o jacobiano de 44 coordenadas fecha à identidade dentro da precisão numérica.

## Classificação da representação

O resultado é

\[
D(c)=+I_2,\qquad D(s_{01})=D(s_{02})=D(s_{12})=-I_2.
\]

Portanto, sob a identificação comum de referenciais e cartas, o núcleo realiza

\[
\boxed{\ker H_L\simeq \mathrm{sgn}\oplus\mathrm{sgn},}
\]

isto é, duas cópias da representação sinal unidimensional de `S3`. **Não** é a representação irredutível padrão bidimensional `2_{S3}`: o ciclo não tem autovalores `exp(±2 pi i/3)`.

## Consequência para a degenerescência e para a forma cúbica

A simetria classifica os dois modos como equivalentes sob `S3`, mas `sgn` é unidimensional e aparece com multiplicidade dois. Assim, `S3` por si só **não força** a dimensão complexa 2 do núcleo; a degenerescência continua sendo um resultado dinâmico da Hessiana que requer explicação adicional (ou uma simetria maior).

Além disso, as transposições são anti-lineares e trocam `gamma` com `-gamma`. Portanto, não se deve usar a regra de seleção de uma representação linear interna de um único setor para concluir que os coeficientes cúbicos mistos têm de desaparecer. O resultado elimina a explicação baseada no dupleto irredutível padrão, mas **não explica ainda** a pequenez dos termos cúbicos mistos. Essa questão deve permanecer separada no manuscrito até uma análise adicional do jato reduzido e da relação entre os setores `±gamma`.

## Arquivos de reprodução

- `group_word_audit.py`: transformações sequenciais e testes das palavras no espaço de 44 coordenadas.
- `frame_and_projective_chart_transport.py`: matrizes efetivas das transposições na base comum; executar com `s01`, `s02` ou `s12`.
- `cycle_common_basis.py`: matriz efetiva do ciclo na mesma identificação.
- `effective_S3_common_basis.json`: matrizes e resíduos consolidados.
- `final_symmetry_results.json`: dados estruturados, incluindo os testes completos de palavras.

Todos os resultados são numéricos, com diferenças finitas para jacobianos e aritmética de precisão dupla. Eles fornecem forte verificação computacional das relações, não uma prova analítica da invariância da amplitude em todas as cartas ou para toda a família de dados de contorno.

## Qualificação de interpretação (auditoria independente de 25/11/2026)

As matrizes acima devem ser interpretadas como fatores matriciais de intertwiners **anti-lineares** entre os setores `+gamma` e `-gamma`. Assim, `D(s)=-I_2` não constitui, isoladamente, uma representação linear de `S3` no núcleo de um setor fixo. A expressão `sgn ⊕ sgn` descreve apenas os fatores matriciais após a identificação das bases; a ação completa é semilinear. Ver `../SYMMETRY_REVIEW.md` para os resíduos reexecutados e as limitações desta rodada.
