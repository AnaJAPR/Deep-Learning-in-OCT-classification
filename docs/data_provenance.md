# Procedência do OCT-C8 e relação com o pré-treinamento

Investigação de Ana Júlia, feita com os metadados do manifesto adotado (`reports/protocol/manifest_used.csv`, SHA-256 `80d6eedc…103d`) e com fontes públicas. As conclusões são indícios e não comprovação: o OCT-C8 não publica a origem de cada imagem nem identificadores de paciente.

## O que se sabe do conjunto

- Kaggle: `obulisainaren/retinal-oct-c8` ("Retinal OCT C8"), citado na literatura como Subramanian et al. (2022).
- Na distribuição original são 24.000 imagens, 3.000 por classe (AMD, CNV, CSR, DME, DR, DRUSEN, MH, NORMAL), divididas em 18.400 de treino, 2.800 de validação e 2.800 de teste.
- Após a auditoria do projeto, ficaram 23.850 (ver `docs/data_approval.md`).
- A página e os artigos consultados não informam de quais bases cada classe foi retirada nem se a divisão respeita pacientes.

## Indícios no próprio manifesto

O formato das imagens separa as classes em dois grupos bem distintos:

| Classe | Modo de cor | Dimensões mais frequentes (n) |
|---|---|---|
| CNV | escala de cinza (L) | 512×496 (1.581), 768×496 (967), 1536×496 (390) |
| DRUSEN | L | 512×496 (1.838), 768×496 (844), 1536×496 (240) |
| NORMAL | L | 512×496 (1.272), 512×512 (749), 768×496 (705) |
| DME | L | 512×512 (2.275), 512×496 (392), 768×496 (184) |
| AMD | RGB | 1000×512 (3.000) |
| CSR | RGB | 750×500 (2.067), 879×586 (933) |
| DR | RGB | 750×500 (2.864), 879×586 (136) |
| MH | RGB | 750×500 (3.000) |

Gerado com `pandas` sobre as colunas `mode`, `width` e `height` do manifesto. A distribuição completa está em `reports/data_audit/image_dimensions_v1.csv`.

Interpretação:

1. **CNV, DRUSEN, NORMAL e parte de DME** têm o formato típico do conjunto de Kermany et al. (2018): Heidelberg Spectralis, B-scans de 496 linhas em escala de cinza, nas mesmas quatro classes. O bloco 512×512 de DME e NORMAL sugere uma segunda fonte.
2. **AMD, CSR, DR e MH** vêm de outra fonte, em RGB e com tamanhos fixos. As classes do OCTID (Normal, MH, AMD, CSR, DR) coincidem com esse grupo, mas o OCTID tem só cerca de 570 imagens. Chegar a 3.000 por classe sugere aumento de dados ou outra base, o que não foi possível confirmar.

## Consequências para os resultados

- **Atalho de aquisição.** Cor, tamanho e proporção quase identificam o grupo de origem, e cada grupo corresponde a um conjunto de classes. O pipeline converte tudo para RGB e redimensiona para 224 × 224, mas diferenças de textura, contraste e proporção continuam presentes. Isso explica, ao menos em parte, o recall próximo de 1 em AMD e CSR para todos os modelos e a concentração dos erros dentro do grupo Kermany (CNV↔DRUSEN, DRUSEN/DME→NORMAL). O desempenho em 8 classes não deve ser lido como capacidade clínica equivalente em todas as classes.
- **Quase duplicatas entre divisões.** Se as classes RGB foram ampliadas por aumento de dados a partir de poucas imagens, versões transformadas da mesma imagem podem estar no treino e no teste. A auditoria removeu só duplicatas exatas.
- **Pacientes.** O conjunto de Kermany tem vários B-scans por paciente. Sem identificadores, não há como garantir que o mesmo paciente não apareça no treino e no teste.

## Sobreposição com o pré-treinamento do RETFound

- O artigo do RETFound (Zhou et al., Nature, 2023) relata 736.442 imagens OCT no pré-treino: 85,2% do MEH-MIDAS (Moorfields) e 14,8% de uma base pública citada como referência 34.
- 14,8% de 736.442 dá cerca de 108.993 imagens, número muito próximo das 108.309 imagens do conjunto de Kermany. **Há indício forte de que o Kermany OCT fez parte do pré-treino do RETFound OCT.** O nome da referência 34 ainda deve ser conferido no PDF do artigo.
- Se CNV, DRUSEN, NORMAL e parte de DME do OCT-C8 vierem do Kermany, o RETFound pode ter visto essas mesmas imagens, sem rótulo, no pré-treino. O MAE é autossupervisionado, então não houve vazamento de rótulos, mas a familiaridade com as imagens pode favorecer o RETFound nessas classes.
- Os ganhos do RETFound sobre o DINOv3 aparecem justamente em CNV e DME (recall em 10%: 0,84 contra 0,79 e 0,85 contra 0,78). Isso é coerente tanto com especialização de domínio quanto com sobreposição; os dados disponíveis não separam as duas explicações.
- O DINOv3 (LVD-1689M, imagens da web) e o ViT supervisionado (ImageNet-21k) não têm sobreposição documentada com OCT, mas também não foi verificada.

**Como relatar:** a vantagem do RETFound é consistente, mas pode refletir sobreposição parcial entre o pré-treino e o OCT-C8, além da especialização de domínio. Não afirmar independência entre os dois.

## Verificações recomendadas (trabalho futuro)

1. Conferir no artigo do RETFound qual é a referência 34.
2. Comparar hashes perceptuais (por exemplo, dHash 8×8) entre o OCT-C8 e o Kermany OCT2017 para medir a sobreposição.
3. Procurar quase duplicatas entre treino e teste nas classes RGB, também com hash perceptual.
4. Repetir a comparação DINOv3 − RETFound só nas classes RGB e só nas classes do grupo Kermany.

## Fontes

- Kaggle, Retinal OCT C8: https://www.kaggle.com/datasets/obulisainaren/retinal-oct-c8
- Zhou et al., A foundation model for generalizable disease detection from retinal images, Nature 622, 156–163 (2023): https://www.nature.com/articles/s41586-023-06555-x
- Kermany et al., Identifying medical diagnoses and treatable diseases by image-based deep learning, Cell 172 (2018).
- Visão geral de bases OCT públicas (inclui OCTID e Kermany): https://pmc.ncbi.nlm.nih.gov/articles/PMC11312046/
