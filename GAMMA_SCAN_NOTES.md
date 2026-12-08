# Varredura de robustez em gamma — Seção 8

Valores históricos preservados: `gamma = 0.1, 0.5, 1.0, 2.5`; ramos de paridade `0, 1`; `jS=20`; `jL=rho*jS`.

## Dados históricos

Os arquivos `gamma_scan_summary.csv`, `gamma_scan_all_64_lifts_historical.csv` (64 levantamentos: quatro raízes × quatro gammas × dois ramos) e `gamma_scan_tolerances.csv` preservam as execuções históricas. Os levantamentos completos usaram tolerância absoluta `rtol=0`, `atol=2e-14`; a busca das raízes reduzidas usou resíduo euclidiano `<1e-8`. Os rastreamentos globais anteriores usaram tolerância absoluta `<2e-12`. Esses critérios estão registrados e não foram retroativamente reclassificados como resultados do solver relativo.

## Driver de reprodução

A rotina `code/run_gamma_scan.py` executa as quatro gammas, os dois ramos e os dois sinais de `mu`, usando por padrão a convenção absoluta histórica e registrando todos os parâmetros em arquivos de saída. A execução completa usa 4000 inícios por sistema reduzido:

```bash
python code/run_gamma_scan.py
```

Os resultados novos são gravados em `results/gamma_scan/recomputed/`, sem sobrescrever os dados históricos. Para usar o critério misto atualizado:

```bash
python code/run_gamma_scan.py --solver-rtol 1e-12 --solver-atol 1e-14
```

A comparação do solver no ponto limite para `gamma=0.7` está em `results/solver_tolerance_comparison.json`. O polimento final absoluto melhora o resíduo, mas não transforma a evidência de dupla precisão em certificação do núcleo.
