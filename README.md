# EPRL Lorentziano (3+2) — manuscrito e suplemento reproduzível

Este pacote foi sincronizado com o manuscrito mais recente fornecido em 8 de dezembro de 2026. O fonte em `paper/` não é mais a versão de 30/11: ele incorpora a introdução e a discussão de prior art atualizadas, o parágrafo da norma de Frobenius, a referência ao preprint anterior e as correções editoriais listadas no relatório de auditoria. O PDF foi recompilado a partir desse fonte.

## Estrutura

- `paper/`: fonte LaTeX atual, PDF compilado e as duas figuras usadas pelo manuscrito.
- `code/`: scripts canônicos da reconstrução, ação, gradiente/Hessiana, continuação complexa, análise local e varredura em `gamma`.
- `results/`: dados reproduzidos, logs e metadados dos critérios numéricos.
- `exploratory_symmetry/`: testes exploratórios de transporte de cartas e simetria semilinear. São suplementares, não parte da cadeia principal de reprodução.
- `AUDIT_REPORT.md`, `AUDITORIA_FINAL.md`, `SYMMETRY_REVIEW.md`: auditorias e limitações.

## Ambiente de referência

- Python 3.13.5
- NumPy 2.3.5
- SciPy 1.17.0
- JAX 0.9.0.1 / jaxlib 0.9.0.1
- `pdflatex` (TeX Live)

As rotinas JAX habilitam `jax_enable_x64=True`. Outros ambientes podem produzir diferenças de arredondamento, especialmente perto de `rho_L`, onde a Hessiana é mal condicionada.

## Compilar o manuscrito

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error Manuscrito_EPRL_revisado.tex
pdflatex -interaction=nonstopmode -halt-on-error Manuscrito_EPRL_revisado.tex
```

O pacote distribuído contém apenas o `.tex`, o PDF final e as figuras; arquivos temporários `.aux`, `.log` e `.out` foram removidos.

## Reprodução das verificações principais

A partir da raiz do pacote:

```bash
python code/reconstruct_lorentz_frames.py
python code/check_full_eprl_stationarity.py
python code/hessian_scan.py
python code/scan_hessian_table.py
python code/regge_phase_sweep.py
```

A varredura da fase de Regge deve terminar com 80 casos, nenhuma falha e nenhum caso de sinal incorreto. A maior discrepância registrada é aproximadamente `8.86e-10` rad; o maior resíduo das verificações geométrico-espectrais por face é `2.47e-11`.

### Continuação complexa e parceiro de paridade

```bash
python code/generate_complex_continuation_results.py
python code/parity_hessian_scan.py
```

Os comandos geram, respectivamente, `results/complex_continuation_results.csv` (22 linhas, duas trajetórias e coeficientes de escala) e `results/parity_hessian_scan.csv` (90 pontos da continuação no parceiro de paridade, incluindo os três pontos citados no texto). A continuação complexa rastreia somente as trajetórias iniciadas pelas duas sementes reais; não é uma enumeração global das selas complexas.

### Redução local e levantamento ao sistema completo

Exemplo para um ramo:

```bash
python code/ls_bifurcation.py --branch 0 --gamma 0.7 --mu=1.27e-6 --starts 4000 --out results/ls_example
```

Para reproduzir os dois sinais de `mu` e os dois ramos, use o orquestrador:

```bash
python code/reproduce_section6.py --branch both --mu both --starts 4000 --continuation-target 0.91 --outdir results/section6_reproduction
```

O script `ls_bifurcation.py` usa continuação geométrica e verifica a distinção dos estados acompanhados. Quando a análise é feita exatamente em `rho_L`, aplica um polimento final absoluto (`rtol=0`, `atol=2e-14`). A tolerância absoluta de `1e-15` não é usada: em dupla precisão, o Newton estagna em resíduos da ordem de `1e-14`. A comparação entre o critério misto padrão e o polimento está em `results/solver_tolerance_comparison.json`.

O critério padrão do solver geral é

`||grad||_inf <= atol + rtol * max(1, ||grad_initial||_inf)`

com `rtol=1e-12` e `atol=1e-14`. Portanto, reduzir apenas `atol` não torna o critério mais estrito quando `rtol` permanece ativo.

### Varredura em gamma

O diretório `results/gamma_scan/` preserva os CSVs históricos usados na tabela do manuscrito. Esses dados foram obtidos com critério absoluto nos levantamentos completos (`rtol=0`, `atol=2e-14`) e filtro de resíduo `1e-8` nas raízes reduzidas. O driver agora incluído permite regenerar os resultados e registrar todas as tolerâncias:

```bash
python code/run_gamma_scan.py
```

A execução padrão faz 16 análises (quatro valores de `gamma`, dois ramos e dois sinais de `mu`), com 4000 inícios cada; pode levar algum tempo. Os novos resultados são gravados em `results/gamma_scan/recomputed/`, sem sobrescrever os CSVs históricos. Para testar outra política do solver, passe `--solver-rtol` e `--solver-atol` explicitamente.

## Limitações científicas que permanecem

1. A dimensão exata do núcleo não foi certificada por aritmética intervalar ou precisão arbitrária.
2. A função complementar da redução de Lyapunov–Schmidt não é resolvida numericamente; a eliminação é formal.
3. Quatro raízes encontradas por multistart não provam exaustividade do sistema reduzido nem do sistema completo de 44 coordenadas.
4. Os valores singulares e alguns coeficientes projetados dependem da carta e da trajetória numérica; as tolerâncias estão registradas nos arquivos de resumo.
5. Não foram calculados ciclos descendentes ou números de interseção de Lefschetz.
6. Os pontos unitários abaixo do limiar não foram identificados como geometrias simpliciais euclidianas; falta reconstrução geométrica e comparação com Regge euclidiano.
7. Os testes em `exploratory_symmetry/` descrevem intertwiners semilineares entre setores `gamma` e `-gamma`, não uma representação linear de `S3` em um setor fixo.

A contribuição deve ser lida como um estudo explícito e numericamente controlado da família simétrica `(3+2)`, não como uma nova demonstração geral da estrutura assintótica EPRL.
