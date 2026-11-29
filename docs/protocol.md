# Protocolo experimental utilizado

Parte comum e modelos de Paula abaixo; modelos de Ana Júlia na seção final. Ambas usaram o mesmo manifesto (`80d6eedc…103d`), as mesmas listas, a mesma geometria de imagem, o mesmo avaliador e o mesmo orçamento de busca.

## Modelos de Paula

Referência estruturada: `configs/protocol_current.json`. Configurações de cada execução e registros de seleção são a evidência primária. A revisão conjunta deve ser documentada com os nomes reais; o indicador `budget_reviewed=true` sozinho não identifica a revisora.

## Modelos congelados

Uma extração por backbone, pesos fixos e modo de avaliação. Embeddings armazenados em float32. Regressão logística com StandardScaler ajustado somente na fração de treino usada. Busca C = [0.001, 0.01, 0.1, 1, 10], solver lbfgs e máximo de 1.000 iterações. Seleção por macro-F1 de validação; empate favorece menor C. Candidatos sem convergência são descartados.

## Ajuste parcial DINOv3

10% do treino, 1.824 imagens, sementes 17/42/2026; duas taxas por semente: 1e-5 e 3e-5. AdamW, weight decay 0.01, limite 15 épocas, paciência 5. Dois últimos blocos e cabeça: 25.202.696 parâmetros treináveis de 303.137.800. Batch 2, acumulação 8, batch efetivo nominal 16, validação batch 8, precisão mista. Imagens processadas novamente, sem reutilização de embeddings congelados e sem aumentos de dados.

Selecionar época e taxa pela validação; empate entre taxas favorece a menor. Foram seis treinamentos candidatos e três configurações selecionadas, não seis repetições independentes. A semente 42 selecionada melhorou na época 15; registrar o limite de treinamento.

## Avaliação e relato

Macro-F1 principal; accuracy, balanced accuracy, AUROC um-contra-resto por classe e média, recall por classe e matrizes de confusão. Ordem fixa: AMD, CNV, CSR, DME, DR, DRUSEN, MH, NORMAL. Validação e teste auditados não são perfeitamente balanceados. Igualdade de accuracy e balanced accuracy é testada em dados sintéticos balanceados, não exigida nos dados auditados.

Comparações pareadas por fração, semente, manifesto e IDs. Média e desvio-padrão amostral entre sementes; não interpretar o desvio como intervalo de confiança. Teste apenas após encerrar escolhas. Foram concluídas 29 avaliações finais no teste fixo de 2.797 imagens: 26 classificadores lineares e três checkpoints DINOv3 de ajuste parcial em 10%. A tabela está em `reports/results/test_summary.csv`; a validação permanece separada em `validation_summary.csv`.

## Tempo e retomada

Separar extração, busca linear, treino parcial e custo total da busca. `selected_run_epoch_seconds` soma treino, validação e checkpoint das épocas de um candidato, sem carregar o modelo, avaliar novamente o melhor estado ou compactar backups. `peak_allocated_gib` é memória alocada pelo PyTorch, não todo o uso da GPU.

Checkpoints incluem pesos treináveis, otimizador, scaler e estados aleatórios. Retomada na fronteira de época. A recuperação dos três checkpoints para inferência foi relatada durante a avaliação final e os resultados estão preservados. Isso não demonstra a retomada do treinamento com o estado do otimizador, que permanece sem teste comprovado. Preservar os pesos originais/revisão e os checkpoints ajustados correspondentes aos hashes de seleção.

## Caminhos e reprodução

Após organização, `run_path`, `metrics_path` e `predictions_path` do consolidado são relativos à raiz. `source_run_path` preserva a localização no backup. Não reescrever hashes nem os caminhos internos dos registros históricos de seleção. O script de organização faz cópias verificadas, sem apagar arquivos originais.

## Modelos de Ana Júlia

Referência estruturada: `configs/protocol_ana.json`. Registros da execução: `reports/ana_execution/` (protocolo, ambiente, log das sessões e checksums de todos os arquivos gerados).

**Execução.** Kaggle, GPU Tesla T4, Python 3.13 e torch 2.11 do próprio ambiente, sem ambiente virtual. Foram três sessões: parte 1, parte 2 e conclusão da CNN 100%. Os notebooks estão em `notebooks/05-ana-parte1-retfound-vit-ft.ipynb` e `notebooks/06-ana-parte2-ft-cnn-teste.ipynb`. O código dos módulos vai embutido nos notebooks e é idêntico a `src/` (`CODE_HASH` `47c4c2d5…`). `verify_lists` conferiu o manifesto e as 17 listas em todas as sessões.

**Pesos e vetores.**

| Modelo | Pesos | Vetor | Normalização |
|---|---|---|---|
| RETFound OCT | `YukunZhou/RETFound_mae_natureOCT` (`RETFound_mae_natureOCT.pth`, SHA-256 registrado em `reports/embeddings/retfound/`) com `models_vit.RETFound_mae` oficial (commit `42bae988`) | média dos tokens de patch + `fc_norm`, padrão oficial do RETFound (`global_pool=True`), 1.024 dim. | ImageNet |
| ViT-L/16 supervisionado | timm `vit_large_patch16_224.augreg_in21k_ft_in1k` | CLS após a norm final, 1.024 dim. | 0,5/0,5 |
| CNN do zero | sem pré-treino; 4 estágios (32–256 canais), GroupNorm, 1,18 M de parâmetros | — | ImageNet |

O carregamento do RETFound interrompe a execução se faltar qualquer chave do encoder. O digest dos tensores carregados também é registrado. A extração foi feita com batch 16 em float16, e os vetores foram salvos em float32. Um teste de alinhamento confere que a mesma imagem tem o mesmo vetor isolada e dentro do batch (cosseno > 0,999).

**Geometria.** Igual à de Paula: RGB, resize integral bicúbico para 224 × 224, sem recorte e sem aumento de dados. Não foi usado o `Resize(256) + CenterCrop(224)` de `util/datasets.py` do RETFound.

**Classificador linear.** Rotina `fit_linear` idêntica à de Paula: StandardScaler só no subconjunto, C ∈ {0,001; 0,01; 0,1; 1; 10}, lbfgs, até 1.000 iterações, escolha pelo macro-F1 de validação, empate para o menor C. São 13 seleções por backbone.

**Ajuste parcial RETFound.** Mesmo orçamento do DINOv3:
- dois últimos blocos e uma cabeça nova; `fc_norm` e os demais blocos congelados;
- AdamW, weight decay 0,01, taxas 1e-5 e 3e-5;
- 15 épocas, paciência 5;
- batch 2 × acumulação 8, avaliação com batch 8, precisão mista;
- 10% do treino, sementes 17, 42 e 2026.

Foram 6 candidatos e 3 seleções. A taxa 3e-5 venceu nas três sementes, com melhores épocas 12, 10 e 13. São 25.200.648 parâmetros treináveis, contra 25.202.696 no DINOv3. A diferença vem da arquitetura dos blocos.

**CNN do zero.** Rotina `fit_partial` com todos os pesos treináveis:
- AdamW, weight decay 1e-4, taxas 3e-4 e 1e-3;
- até 30 épocas, paciência 8, batch 32;
- semente 17 nas cinco frações: 10 candidatos e 5 seleções.

As imagens foram pré-processadas uma vez para a memória (uint8), com o mesmo pré-processamento e conferência do hash de cada arquivo. Isso foi verificado contra o tensor do pipeline normal. GroupNorm substitui BatchNorm porque `fit_partial` salva só parâmetros, e não buffers. Em 10% e 25% a CNN ainda melhorava na época 30.

**Teste.** Rodou numa etapa separada, depois de gravados os registros de seleção. Antes de avaliar, confere os hashes de `classifier.joblib` e `best.pt` e o hash de cada configuração. Nenhuma escolha foi feita depois do teste.

**Retomada.** Extrações e execuções concluídas foram reaproveitadas entre sessões, com conferência de hashes. A retomada no meio de um treino (a partir de `last.pt`) não foi exercitada.
