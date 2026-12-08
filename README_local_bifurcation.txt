# Análise local de dois modos em torno de rho_L

Este arquivo documenta a cadeia de cálculo local. Não pressupõe nem demonstra uma dobra genérica unidimensional.

## Scripts

- `code/local_fold_analysis.py`: continuação refinada no primeiro ramo real, varredura dos menores valores singulares e cálculo do jato projetado.
- `code/parity_hessian_scan.py`: varredura correspondente no parceiro de paridade; gera `results/parity_hessian_scan.csv` e reproduz os coeficientes 5.276, 5.250 e 5.247 citados no manuscrito.
- `code/ls_bifurcation.py`: redução quadrática projetada, busca multistart das raízes e levantamento numérico ao sistema completo de 44 coordenadas.
- `code/reproduce_section6.py`: orquestração das execuções dos dois ramos e dos dois sinais de mu.

## Tolerância do solver

O solver geral usa `||grad||_inf <= atol + rtol*max(1,||grad_0||_inf)`, com padrão `rtol=1e-12`, `atol=1e-14`. No ponto exato `rho_L`, `ls_bifurcation.py` executa um polimento final com `rtol=0`, `atol=2e-14`. O alvo absoluto `1e-15` não é robustamente atingível em dupla precisão: as iterações podem estagnar com resíduos de ordem `1e-14`.

A comparação entre o critério misto e o polimento final está em `results/solver_tolerance_comparison.json`, incluindo os menores valores singulares e a razão cúbica mista para a mesma carta e o mesmo caminho de continuação.

## Reprodução

A partir da raiz do pacote:

```bash
python code/local_fold_analysis.py
python code/parity_hessian_scan.py
python code/ls_bifurcation.py --branch 0 --gamma 0.7 --mu=1.27e-6 --starts 4000 --out results/ls_b0_pos
python code/ls_bifurcation.py --branch 0 --gamma 0.7 --mu=-7.3e-7 --starts 4000 --out results/ls_b0_neg
```

Os resultados são numéricos em dupla precisão. Eles sustentam dois modos numericamente suaves e quatro raízes da truncação quadrática nos pontos testados, mas não provam a dimensão exata do núcleo, a exaustividade das raízes, a existência de uma forma normal rigorosa ou a contribuição de qualquer sela à integral original.
