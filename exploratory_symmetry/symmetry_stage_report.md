# Auditoria da ação de simetria no núcleo EPRL (3+2)

## Convenções

- Ponto de referência: `rho_L = sqrt(31)/6 = 0.9279607271383369`.
- Ramo usado na continuação: `branch=1`.
- `jS=20`, `gamma=0.7`.
- Núcleo normalizado pela forma bilinear: `Q^T Q = I`.
- As três transposições são tratadas como transformações de Pin anti-lineares, que relacionam os setores `gamma` e `-gamma`.

## Ciclo próprio c=(012)

Foi usada a orientação de arestas preservada pelo ciclo:

`(01),(12),(20),(03),(04),(13),(14),(23),(24),(34)`.

Resultados:

- erro relativo de covariância da Hessiana: `1.4498e-11`;
- resíduo de preservação do núcleo: `2.3686e-11`;
- `||J_c^3-I_44|| = 1.5848e-10`;
- matriz efetiva na base comum do núcleo: `D(c)=I_2 + O(1e-11)`.

A ação do ciclo nos dois modos suaves é, portanto, numericamente trivial. Isso não corresponde à representação irredutível padrão bidimensional de `S_3`, para a qual o ciclo teria autovalores `exp(±2 pi i/3)`.

## Transposições (Pin anti-linear)

Para cada transposição, a reflexão espacial foi fatorada como uma rotação própria seguida da reflexão fixa induzida por conjugação complexa do espinor. A covariância dos espinores de contorno foi verificada com resíduos da ordem de `1e-15`.

A transformação anti-linear foi testada como um intertwiner entre `H(-gamma)` e `H(+gamma)`. Em cada caso:

| Transposição | erro relativo de covariância da Hessiana | resíduo de preservação do núcleo |
|---|---:|---:|
| (01) | `1.9689e-11` | `2.0833e-11` |
| (02) | `2.3155e-11` | `3.7451e-11` |
| (12) | `3.2613e-11` | `5.0721e-11` |

Matrizes efetivas de transição, nas cartas orientadas próprias de cada transformação:

### (01)

\[
D_{01}\simeq\begin{pmatrix}1&-3.87\times10^{-8}\\-3.87\times10^{-8}&-1\end{pmatrix}.
\]

### (02)

\[
D_{02}\simeq\begin{pmatrix}
1.179351+0.018907i&-3.26\times10^{-8}-2.24\times10^{-9}i\\
-3.44\times10^{-8}+4.76\times10^{-10}i&-1.179351+0.018907i
\end{pmatrix}.
\]

### (12)

\[
D_{12}\simeq\begin{pmatrix}
-1.088151-0.165644i&6.29\times10^{-9}+1.26\times10^{-9}i\\
-7.64\times10^{-9}+1.04\times10^{-10}i&-1.088151+0.165644i
\end{pmatrix}.
\]

**Cuidado de interpretação:** essas três matrizes são intertwiners entre cartas de arestas orientadas diferentes. Não devem ser multiplicadas nem tratadas como três matrizes de uma representação de `S_3` antes de construir as transições de carta que reconduzem todas elas a uma mesma orientação de arestas. O fato robusto neste estágio são os resíduos de covariância e preservação do núcleo.

## Conclusão provisória

Os dados sustentam uma simetria própria `C_3` no setor de `gamma` fixo, que age trivialmente sobre o núcleo bidimensional. As transposições geométricas são implementadas por transformações de Pin anti-lineares e relacionam os setores `gamma` e `-gamma`; não constituem, no formalismo testado, simetrias lineares internas do mesmo setor de `gamma`.

Portanto, a hipótese `ker H_L ~= 2_{S_3}` não está confirmada e, na sua forma usual, é contrariada pelo resultado do ciclo. Para decidir se existe uma explicação estrutural alternativa para a forma cúbica, ainda é necessário construir as transições entre cartas de orientação de arestas e expressar as três transposições numa base comum.
