# Resultados de Ana Júlia e comparação com os modelos de Paula

Números gerados por `scripts/analise_todos_modelos.py`. Teste fixo com 2.797 imagens. Todas as configurações foram escolhidas na validação; o teste foi calculado uma única vez, depois de gravados os registros de seleção. As métricas de Ana foram recalculadas a partir das previsões salvas e conferem com os JSON (76 arquivos de previsão).

## O que foi executado

| Modelo | Vetor ou adaptação | Execuções |
|---|---|---|
| RETFound OCT (`YukunZhou/RETFound_mae_natureOCT`) | média dos tokens de patch + `fc_norm` (padrão oficial, `global_pool=True`), 1.024 dim. | 13 lineares (1/5/10/25% × 3 sementes + 100%) |
| RETFound OCT, ajuste parcial | 2 últimos blocos + cabeça, 10%, taxas 1e-5 e 3e-5, 15 épocas, paciência 5 | 3 sementes (6 candidatos) |
| ViT-L/16 supervisionado (`vit_large_patch16_224.augreg_in21k_ft_in1k`) | CLS após a norm final, 1.024 dim. | 13 lineares |
| CNN pequena do zero (1,18 M parâmetros, GroupNorm) | todos os pesos, taxas 3e-4 e 1e-3, até 30 épocas, paciência 8 | 5 frações, semente 17 (10 candidatos) |

O protocolo é o mesmo de Paula: mesmo manifesto e listas, resize integral bicúbico 224 sem recorte e sem aumento de dados, StandardScaler só no subconjunto e C ∈ {0,001…10}. O ajuste parcial tem o mesmo orçamento do DINOv3. Os registros estão em `reports/ana_execution/`.

## Macro-F1 no teste (média de 3 sementes; 100% e CNN com uma execução)

| Modelo | 1% | 5% | 10% | 25% | 100% |
|---|---|---|---|---|---|
| RETFound congelado | **0,777** | **0,882** | **0,908** | **0,931** | 0,951 |
| DINOv3 congelado | 0,763 | 0,862 | 0,887 | 0,913 | 0,928 |
| ViT-L supervisionado congelado | 0,761 | 0,860 | 0,884 | 0,905 | 0,925 |
| ResNet-50 congelada | 0,714 | 0,823 | 0,852 | 0,878 | 0,902 |
| CNN do zero | 0,374 | 0,628 | 0,811 | 0,927 | **0,969** |
| RETFound ajuste parcial | | | **0,944** | | |
| DINOv3 ajuste parcial | | | 0,924 | | |

Figura: `reports/figures/all_models_test_learning_curve.png`.

## Respostas às perguntas do nosso plano

**A diferença entre DINOv3 e RETFound varia com a quantidade de rótulos?** Não de forma clara. Nas comparações pareadas (mesma fração e semente), o RETFound fica à frente por 1,4 a 2,3 pontos percentuais em todas as frações. Só 1 dos 13 pares favorece o DINOv3 (1%, semente 17, +0,16 p.p.). O ajuste parcial em 10% mantém a mesma distância (−2,0 ± 0,15 p.p.). A vantagem é estável, sem crescer quando os rótulos diminuem. Tabelas: `paired_dinov3_vs_retfound_test.csv` e `_summary.csv`. Figura: `paired_dinov3_minus_retfound.png`.

**A adaptação melhora os resultados?** Sim, em 10%: +3,7 p.p. no RETFound (+4,0, +3,7 e +3,2 por semente), ganho igual ao do DINOv3 (+3,75). A taxa 3e-5 foi escolhida nas três sementes, com melhores épocas antes do limite (nenhuma melhorou na época 15). Figura: `frozen_vs_partial_ft_retfound_dinov3.png`.

**Qual modelo usa melhor os dados rotulados?** Com até 25% dos rótulos, as representações congeladas superam a CNN do zero, por larga margem até 10%: 0,374 contra 0,777 em 1%. Em 25% a CNN empata com o RETFound congelado, e com 100% chega a 0,969, acima de todos os modelos congelados. Os modelos fundacionais valem mais justamente com poucos rótulos. Com o treino completo, uma CNN pequena treinada na tarefa basta. Isso vem de uma semente só e deve ser descrito assim.

**Quais classes concentram os erros?** Em todos os modelos, os erros se concentram em CNV↔DRUSEN, DRUSEN→NORMAL e DME→NORMAL/CNV. AMD e CSR são quase perfeitas. Em 10%, o RETFound erra menos que o DINOv3 em CNV (0,84 contra 0,79 de recall) e DME (0,85 contra 0,78). O ajuste parcial reduz sobretudo DRUSEN→NORMAL (13,8% → 5,4%). Com 1%, a CNN não reconhece DME nem DR (recall 0). Tabelas: `all_models_recall_per_class.csv` e `all_models_confusion_pairs_summary.csv`. Figuras: `recall_per_class_p01.png`, `recall_per_class_p10.png` e 34 matrizes `confusion_<modelo>_...`.

## Custo (GPU T4; `all_models_cost_summary.csv`)

| Etapa | RETFound | ViT-L sup. | DINOv3 | CNN |
|---|---|---|---|---|
| Extração de 23.850 vetores | 20,5 min | 6,8 min | 32,3 min | — |
| Busca linear (13 × 5 valores de C, CPU) | 5,6 min | 3,4 min | 4,5 min | — |
| Ajuste parcial, 6 candidatos | 144 min | — | 158 min | — |
| CNN, 10 candidatos | — | — | — | 129 min |

Pico de memória alocada pelo PyTorch: ~1,2 GiB na extração, ~1,5 GiB no ajuste parcial e ~1,9 GiB na CNN.

Os tempos de extração não comparam modelos. A leitura das imagens domina o tempo, e o ViT rodou logo depois do RETFound, na mesma sessão, com as imagens já em cache no disco. O DINOv3 rodou em outra sessão.

## Limitações específicas desta parte

- O vetor do RETFound (média dos patches) difere do usado no DINOv3 e no ViT (CLS). Cada modelo segue sua recomendação oficial, mas o pooling é um fator a mais na comparação.
- O ambiente foi o do Kaggle (Python 3.13, torch 2.11, timm 1.0.30), e não o recomendado pelo RETFound (Python 3.11, timm 0.9). A arquitetura e os pesos são os mesmos, e o carregamento confere todas as chaves do encoder.
- **Sobreposição com o pré-treino.** O RETFound OCT foi pré-treinado em 736.442 imagens, 14,8% delas de uma base pública. Esse número (cerca de 109 mil) bate com o conjunto de Kermany. CNV, DRUSEN, NORMAL e parte de DME do OCT-C8 têm o formato do Kermany. A vantagem do RETFound, maior justamente em CNV e DME, pode refletir sobreposição de imagens (sem rótulos) e não só especialização de domínio. Ver `docs/data_provenance.md`.
- **Atalho de aquisição.** AMD, CSR, DR e MH vêm de outra fonte (RGB, tamanhos fixos), e quase todos os modelos acertam essas classes perto de 100%. O desempenho em 8 classes mistura reconhecimento de doença com reconhecimento da origem da imagem.
- A CNN tem uma semente. Em 10% e 25% ela ainda melhorava na época 30, então o limite de épocas pode tê-la prejudicado nessas frações.
- O desvio entre sementes mede variação de amostragem e treino, não é intervalo de confiança. Também não há separação por paciente comprovada.
- Não foram executados: ajuste parcial em 1%, mais sementes da CNN e OCTDL.
