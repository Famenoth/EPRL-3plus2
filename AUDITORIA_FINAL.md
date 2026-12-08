# Auditoria final atualizada — EPRL Lorentziano (família 3+2)

**Base desta revisão:** manuscrito recebido em 8/12/2026, sincronizado em `paper/Manuscrito_EPRL_revisado.tex`, scripts e resultados no mesmo pacote.

## Resultado executivo

O pacote agora está sincronizado com o manuscrito atual, inclui as figuras, recompila o PDF e contém os dados que sustentam as leis de escala da continuação e a varredura do parceiro de paridade. Também foi acrescentado um driver único para a varredura em `gamma`.

**Decisão de solver:** não exigir `atol=1e-15`, porque em dupla precisão o Newton estagna com resíduos da ordem de `1e-14`. O solver geral mantém `rtol=1e-12`, `atol=1e-14`; no ponto exato `rho_L`, `ls_bifurcation.py` aplica um polimento final com `rtol=0`, `atol=2e-14`. A comparação no mesmo caminho mostra o gap espectral variando de aproximadamente 6.6 para 7.3 ordens de grandeza, e a razão cúbica mista diminuindo de `4.21e-6` para `8.05e-7`. Isso é evidência numérica dependente do procedimento, não uma prova do núcleo exato.

## Itens resolvidos nesta rodada

1. `paper/` atualizado a partir do manuscrito recebido em 8/12/2026; PDF recompilado em 31 páginas.
2. Figuras `fig3_complex_saddle_continuation.png` e `fig4_regge_phase_verification.png` incluídas no diretório `paper/`.
3. Corrigidos `**` em torno de `\\paragraph{Perspectivas.}`, `\\stepcounter{equation}` duplicados, a frase sobre o sinal do determinante, “bari-cêntricas”, referência Barrett 2011 incompleta e `hyperref` sem `hidelinks`.
4. Reescrita a atribuição bibliográfica dos pontos unitários: a literatura contextualiza saddles euclidianos, mas os pontos unitários encontrados aqui não são identificados automaticamente com eles.
5. Gerado `complex_continuation_results.csv` e incluído seu script gerador.
6. Gerado `parity_hessian_scan.csv`, que reproduz 5.276, 5.250 e 5.247, com script gerador.
7. Criado `run_gamma_scan.py`, com 16 execuções para quatro gammas, dois ramos e dois sinais de `mu`; os novos resultados não sobrescrevem os CSVs históricos.
8. Metadados de tolerância acrescentados aos resumos históricos; README e documentação local atualizados.
9. Removidos artefatos de compilação, `__pycache__`, arquivos de versões arquivadas e cópias duplicadas dos scripts exploratórios.

## Verificação de compilação

O fonte sincronizado foi compilado duas vezes com `pdflatex -interaction=nonstopmode -halt-on-error`, com sucesso. PDF gerado: 31 páginas. Permanecem alguns avisos de `Overfull \\hbox` e avisos de strings Unicode do `hyperref`; eles não impedem a compilação. O pacote final não inclui os artefatos de build.

## Limitações científicas que continuam abertas

- A dimensão exata do núcleo não foi certificada por aritmética intervalar ou precisão arbitrária.
- A função complementar `y(s,mu)` não é resolvida numericamente.
- As quatro raízes do sistema reduzido e seus levantamentos não demonstram exaustividade.
- As quantidades da Hessiana dependem da carta e da trajetória numérica.
- Não foram calculados ciclos descendentes ou números de interseção de Lefschetz.
- Os pontos unitários abaixo do limiar não foram reconstruídos como geometrias simpliciais euclidianas nem comparados com a ação de Regge euclidiana.
- Os testes de simetria são semilineares entre setores `gamma` e `-gamma`, não uma representação linear de `S3` num setor fixo.

**Parecer:** o pacote está tecnicamente mais completo e coerente. Antes de submissão, ainda recomendo uma leitura científica final das demonstrações e uma revisão do inglês, além de manter explicitamente as limitações acima.
