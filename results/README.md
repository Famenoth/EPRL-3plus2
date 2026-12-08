# Resultados de referência

- `lorentz_frame_reconstruction.json`: referenciais, lifts, alinhamento e fechamento em rho=0.95.
- `eprl_full_stationarity_report.json`: gradiente completo por diferenças finitas centradas.
- `hessian_table_scan.csv`: seis pontos da tabela de Hessiana e dois ramos.
- `regge_phase_sweep_80cases.log`: saída integral da varredura de 80 configurações.
- `continuation_branch*_reference.json`: continuação dos dois ramos em cinco valores abaixo de rho_L.
- `ls_b0_*_4000.*`: quatro raízes reduzidas e levantamentos no ramo 0, com 4000 inícios para cada sinal de mu.
- `ls_b0_*_track*`: acompanhamento geométrico das quatro raízes até rho=0.95 (mu positivo) e rho=0.91 (mu negativo), usando 250 inícios; as raízes e os levantamentos são os mesmos encontrados com 4000 inícios.
- `ls_b1_*`: verificações de levantamento no parceiro de paridade, com a carta projetiva própria desse ramo.
- `orchestrator_smoke_test/`: execução integrada do orquestrador para branch 0 e mu negativo, com 100 inícios; confirma o fluxo e o tratamento correto do argumento negativo.
- `complex_continuation_results.csv`: 22 pontos reproduzidos para as duas trajetórias iniciadas no par lorentziano, incluindo os quocientes usados para ajustar as leis de escala.
- `parity_hessian_scan.csv`: 90 pontos da varredura no parceiro de paridade; contém as linhas que reproduzem 5.276, 5.250 e 5.247.
- `solver_tolerance_comparison.json`: comparação de mesmo caminho entre o critério misto e o polimento absoluto em `rho_L`.
- `gamma_scan/`: CSVs históricos (64 levantamentos) e documentação de tolerâncias; `code/run_gamma_scan.py` grava as novas execuções em `gamma_scan/recomputed/`.
