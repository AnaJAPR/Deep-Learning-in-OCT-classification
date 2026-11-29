# Classificação de OCT com poucos dados rotulados

**Modelos Fundacionais Visuais Gerais versus Especializados para Classificação de OCT com Poucos Dados Rotulados**

Paula Eduarda de Lima e Ana Júlia Amaro Pereira Rocha.

Investigamos se representações gerais do DINOv3 podem igualar ou superar RETFound OCT, especializado em retina, quando há poucos exemplos rotulados de treino.

## Estado atual

Experimentos concluídos e avaliados no teste (2.797 imagens), com seleção exclusivamente pela validação:

| Modelo | Responsável | Execuções |
|---|---|---|
| DINOv3 ViT-L/16 congelado + ajuste parcial em 10% | Paula | 13 lineares + 3 ajustes |
| ResNet-50 congelada | Paula | 13 lineares |
| RETFound OCT congelado + ajuste parcial em 10% | Ana Júlia | 13 lineares + 3 ajustes |
| ViT-L/16 supervisionado congelado | Ana Júlia | 13 lineares |
| CNN pequena do zero | Ana Júlia | 5 frações, 1 semente |

Macro-F1 no teste (média de 3 sementes nas frações reduzidas):

| Modelo | 1% | 5% | 10% | 25% | 100% |
|---|---:|---:|---:|---:|---:|
| RETFound congelado | 0,777 | 0,882 | 0,908 | 0,931 | 0,951 |
| DINOv3 congelado | 0,763 | 0,862 | 0,887 | 0,913 | 0,928 |
| ViT-L supervisionado | 0,761 | 0,860 | 0,884 | 0,905 | 0,925 |
| ResNet-50 | 0,714 | 0,823 | 0,852 | 0,878 | 0,902 |
| CNN do zero | 0,374 | 0,628 | 0,811 | 0,927 | 0,969 |
| RETFound ajuste parcial | | | 0,944 | | |
| DINOv3 ajuste parcial | | | 0,924 | | |

O RETFound supera o DINOv3 em todas as frações (diferença pareada de 1,4 a 2,3 p.p.), sem que a vantagem cresça com menos rótulos. O ajuste parcial acrescenta cerca de 3,7 p.p. aos dois. A vantagem do RETFound pode refletir sobreposição entre seu pré-treino e o OCT-C8 (`docs/data_provenance.md`). Análise completa em `reports/interpretation_ana.md`.

## Dados e protocolo

O OCT-C8 auditado contém 23.850 imagens: 18.260 de treino, 2.793 de validação e 2.797 de teste. O manifesto adotado, seu hash e a aprovação registrada estão em [docs/data_approval.md](docs/data_approval.md).

| Fração de treino | Imagens |
|---|---:|
| 1% | 180 |
| 5% | 910 |
| 10% | 1.824 |
| 25% | 4.564 |
| 100% | 18.260 |

As frações usam piso por classe após a auditoria. As sementes são 17, 42 e 2026; as amostras são aninhadas em cada semente. Validação e teste permanecem fixos. O custo de rótulos da validação também deve ser reportado. Em 100%, os classificadores determinísticos são executados uma vez.

Treino ajusta os modelos e o StandardScaler. Validação seleciona configurações por macro-F1. Teste é reservado à avaliação final. Nunca listar todas as imagens das pastas como substituição do manifesto.

## Organização real do repositório

| Caminho | Conteúdo |
|---|---|
| `data/manifests/` | Inventários, manifesto adotado e mapeamento de classes |
| `data/splits/` | Subconjuntos, validação/teste fixos e registro histórico |
| `configs/protocol_current.json`, `configs/protocol_ana.json` | Protocolo estruturado de Paula e de Ana Júlia |
| `docs/` | Aprovação dos dados, protocolo e pendências |
| `notebooks/` | Preparação, protocolo/piloto e execução dos modelos |
| `src/oct_protocol.py` | Subconjuntos, processamento e métricas |
| `src/oct_experiments.py` | Verificação das listas, embeddings e classificadores |
| `src/oct_gpu.py` | Backbones, benchmark e ajuste parcial |
| `src/oct_retfound.py` | RETFound, ViT supervisionado, CNN e ajuste parcial ViT no mesmo contrato |
| `scripts/analise_todos_modelos.py` | Consolidação dos cinco modelos, tabelas e figuras |
| `reports/data_audit/` | Auditoria e decisões de limpeza |
| `reports/protocol/` | Saídas históricas do notebook 02, incluindo piloto de pixels |
| `reports/embeddings/` | Identidade e conclusão das extrações |
| `reports/pilots/` | Benchmarks disponíveis |
| `reports/linear_probe/` | Busca e avaliação dos classificadores lineares |
| `reports/partial_ft/` | Ajuste parcial (DINOv3 e RETFound), históricos e seleção |
| `reports/cnn/` | CNN do zero: candidatos, históricos e seleção |
| `reports/ana_execution/` | Protocolo, ambiente, log e checksums das execuções de Ana |
| `reports/results/` | Tabela por execução e índice de artefatos |
| `figures/` | Exemplos de imagens já presentes |
| `reports/figures/` | Curvas, comparações pareadas, recall por classe e 63 matrizes, em PNG e PDF |

Pastas planejadas só devem ser anunciadas como implementadas quando contiverem arquivos. Pesos, embeddings, ZIPs e classificadores serializados ficam fora do Git.

## Execução

1. Anexar as imagens OCT-C8 e o pacote do protocolo no Kaggle.
2. Usar o mesmo manifesto e listas deste repositório, conferindo hashes.
3. Executar a instalação antes dos imports. O notebook verifica as versões carregadas e informa quando é necessário reiniciar.
4. Selecionar apenas as etapas desejadas nos controles do notebook 03.
5. Para retomar, restaurar os artefatos e usar a mesma configuração. `last.pt` permite retomar na fronteira entre épocas.
6. Preservar arquivos de saída e verificar checkpoints antes da avaliação final.

O pacote esperado por `verify_lists` contém `manifest_used.csv` e `data/splits/registry.json` sob uma mesma raiz. No repositório, o primeiro está em `reports/protocol/manifest_used.csv` e as listas estão em `data/splits/`. Monte esse pacote sem alterar os bytes dos arquivos ao anexar ao Kaggle.

O notebook 03 exporta módulos embutidos. Ao editar o código, mantenha essa cópia e `src/` sincronizados. Alterações de código/configuração podem mudar os identificadores das execuções; não altere os hashes históricos manualmente.

## Modelos (Paula)

DINOv3 usa `facebook/dinov3-vitl16-pretrain-lvd1689m`, revisão `ea8dc2863c51be0a264bab82070e3e8836b02d51`, vetor CLS final de 1.024 dimensões. ResNet-50 usa `ResNet50_Weights.IMAGENET1K_V2`, global average pooling antes da FC, com 2.048 dimensões. Metadados completos em `reports/embeddings/`.

O ambiente verificado usa Transformers 4.56.2, Hugging Face Hub 0.36.2 e Safetensors 0.8.0. Não substituir PyTorch/CUDA indiscriminadamente; consultar os registros de ambiente de cada execução. Tokens ficam nos Secrets e não devem ser versionados.

Imagens são convertidas para RGB e redimensionadas integralmente para 224 × 224, com interpolação bicúbica e sem recorte. Isso altera a proporção original e difere da geometria oficial dos pesos ResNet V2.

## Modelos (Ana Júlia)

RETFound OCT usa `YukunZhou/RETFound_mae_natureOCT` com a arquitetura oficial `models_vit.RETFound_mae` e o vetor oficial: média dos tokens de patch + `fc_norm`, 1.024 dimensões, normalização ImageNet. ViT-L/16 supervisionado usa timm `vit_large_patch16_224.augreg_in21k_ft_in1k`, CLS final, normalização 0,5. A CNN do zero tem 1,18 M de parâmetros e GroupNorm. A mesma geometria acima foi usada em todos, sem o recorte do RETFound oficial. Execução no Kaggle (T4) pelos notebooks 05 e 06, com código idêntico a `src/`. Detalhes em `docs/protocol.md` e `configs/protocol_ana.json`.

## Resultados e limitações

Consulte [reports/README.md](reports/README.md), [reports/interpretation_ana.md](reports/interpretation_ana.md) e [docs/data_provenance.md](docs/data_provenance.md). Os resultados de teste usam 2.797 imagens e configurações escolhidas exclusivamente na validação. Não foi comprovada separação por paciente nem independência dos dados de pré-treinamento. A auditoria remove duplicatas exatas, mas não garante ausência de imagens quase duplicadas. Diferenças de arquitetura, escala e objetivo de pré-treinamento também afetam a comparação.


## Análise local em CPU

Instale `pandas`, `numpy` e `matplotlib`. Para os cinco modelos, rode `python scripts/analise_todos_modelos.py` na raiz: ele recalcula as métricas de Ana a partir das previsões e gera as tabelas `reports/results/all_models_*.csv` e as figuras. O notebook `notebooks/04_analise_resultados_teste.ipynb` cobre os 29 resultados de Paula. Não são necessários GPU, imagens OCT ou checkpoints.

Para organizar relatórios e consolidar custos/erros, na raiz:

```bash
python scripts/organizar_resultados.py
python scripts/consolidar_custos_erros.py
```

O primeiro script copia os relatórios de teste para as pastas canônicas, preserva originais e bloqueia conflitos. Requer os relatórios já extraídos ou seus ZIPs dentro de `reports/`. O segundo usa os relatórios organizados e históricos, sem treinar modelos.

Consulte `reports/interpretation.md`, `reports/interpretation_ana.md` e `docs/octdl_status.md`. A retomada de um treino interrompido a partir de `last.pt` foi implementada, mas não exercitada. Os checkpoints selecionados foram recarregados e conferidos por hash na avaliação final.


No experimento com modelos congelados, RETFound apresentou macro-F1 médio de teste superior ao DINOv3 nas cinco frações, com diferenças entre 0,28 e 1,58 ponto percentual. As diferenças são descritivas e não demonstram superioridade estatística.