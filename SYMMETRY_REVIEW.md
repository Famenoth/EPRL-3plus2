# Nota de interpretação — auditoria de simetria

A pasta `exploratory_symmetry/` contém uma cadeia posterior de testes que transporta explicitamente os referenciais locais, a orientação dos slots de aresta e as cartas projetivas para uma base comum.

Nesta cadeia, os resultados reproduzidos nesta auditoria foram:

- ciclo `c=(012)`: `D(c) = I_2` dentro de erro de covariância `4.76e-11` e resíduo de preservação do núcleo `5.50e-11`;
- transposições `(01)`, `(02)`, `(12)`: fatores matriciais `D(s) = -I_2` com erros de covariância `3.72e-11`, `3.43e-11` e `4.55e-11`, respectivamente;
- relações involutivas `s^2=1`: resíduos do jacobiano completo entre `1.85e-10` e `2.17e-10`.

A interpretação exige cuidado. As transposições são anti-lineares e enviam `gamma` a `-gamma`. Logo, são intertwiners semilineares entre os setores `+gamma` e `-gamma`; os fatores `-I_2`, isoladamente, não constituem uma representação linear de `S3` no núcleo de um setor fixo. A notação `sgn ⊕ sgn` que aparece no relatório computacional original deve ser entendida apenas como descrição dos fatores matriciais, não como classificação linear irrestrita da ação anti-linear.

O ciclo e as três transposições foram reexecutados individualmente. As três relações `s^2=1` também foram reexecutadas. A palavra de seis transposições `(s01 s12)^3` consta do relatório fornecido no diretório, mas não foi reexecutada nesta auditoria por limite de tempo de execução. A rotina alternativa `transposition_canonical_chart_test.py` também não foi validada nesta rodada. Por isso, os testes de simetria permanecem suplementares e não são usados para provar o desacoplamento dos coeficientes cúbicos nem a dimensão do núcleo.

O arquivo `symmetry_stage_report.md` é um relatório histórico anterior, com matrizes em cartas diferentes; suas matrizes não devem ser multiplicadas. O relatório posterior `final_symmetry_audit.md` contém o transporte para uma base comum, mas deve ser lido junto desta nota de interpretação.
