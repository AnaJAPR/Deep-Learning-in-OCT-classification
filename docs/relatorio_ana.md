# Rascunho das seções de Ana Júlia para o artigo

Textos prontos para adaptar no Overleaf: Modelos, Implementação, Custos e Limitações, mais um trecho de Discussão. Os números vêm de `reports/results/all_models_*.csv`; confira antes de colar. A tabela LaTeX está no fim.

---

## Modelos

Comparamos cinco extratores de representação sob o mesmo protocolo.

- **RETFound OCT** (Zhou et al., 2023) é um ViT-L/16 pré-treinado por autoencoder mascarado (MAE) em 736.442 B-scans de OCT. Usamos os pesos `RETFound_mae_natureOCT` e a arquitetura oficial. Como representação, adotamos o padrão do repositório oficial: a média dos tokens de patch, sem o token CLS, seguida de uma LayerNorm, com 1.024 dimensões.
- **DINOv3 ViT-L/16** é pré-treinado por autodestilação em 1,7 bilhão de imagens naturais (LVD-1689M). A representação é o token CLS após a normalização final, também com 1.024 dimensões.
- **ViT-L/16 supervisionado** é o controle Transformer de mesmo porte, pré-treinado com rótulos no ImageNet-21k e ajustado no ImageNet-1k (`augreg_in21k_ft_in1k`), com o CLS final como representação.
- **ResNet-50** (ImageNet-1k, V2) é o controle convolucional, com 2.048 dimensões após o global average pooling.
- **CNN pequena treinada do zero** mede o que se obtém sem pré-treinamento. Tem quatro estágios de duas convoluções 3×3 (32 a 256 canais), GroupNorm, ReLU e max pooling, seguidos de pooling global e uma camada linear, somando 1,18 milhão de parâmetros.

Cada modelo usa o vetor e a normalização recomendados por seus autores. Por isso, a forma de agregação (média dos patches no RETFound, CLS no DINOv3) é um fator adicional da comparação.

## Adaptação

**Modelos congelados.** Extraímos um vetor por imagem uma única vez por modelo e treinamos uma regressão logística multinomial para cada fração e semente. O StandardScaler é ajustado só no subconjunto de treino da execução. O C é escolhido em {0,001; 0,01; 0,1; 1; 10} pelo macro-F1 de validação, com desempate para o menor C. São 13 classificadores por modelo: 4 frações × 3 sementes, mais 100%.

**Ajuste parcial.** Em 10% do treino, ajustamos os dois últimos blocos Transformer e uma nova cabeça linear do RETFound e do DINOv3, mantendo o restante congelado. Isso dá cerca de 25,2 milhões de parâmetros treináveis, de 303 milhões. O orçamento foi o mesmo nos dois modelos:
- AdamW, weight decay 0,01;
- taxas 1e-5 e 3e-5;
- até 15 épocas, paciência 5;
- batch 2 com acumulação 8 (efetivo 16) e precisão mista;
- seleção da taxa e da época pelo macro-F1 de validação.

**CNN do zero.** Mesma rotina de treino, com todos os pesos treináveis, taxas 3e-4 e 1e-3, até 30 épocas, paciência 8 e batch 32, nas cinco frações com uma semente.

## Implementação

Todos os modelos usam o mesmo manifesto auditado (23.850 imagens), as mesmas listas aninhadas por semente e a mesma geometria. As imagens são convertidas para RGB e redimensionadas inteiras para 224 × 224 por interpolação bicúbica, sem recorte e sem aumento de dados. Isso difere do pré-processamento oficial do RETFound (resize para 256 e recorte central de 224), que poderia cortar bordas do B-scan.

Os experimentos rodaram no Kaggle, com GPU NVIDIA Tesla T4 (16 GB), PyTorch 2.11 e timm 1.0. O RETFound recomenda Python 3.11 e timm 0.9; verificamos que todas as chaves do encoder são carregadas e registramos o hash do checkpoint e dos tensores. A extração foi feita em float16, com os vetores armazenados em float32 e salvos em blocos com identificador, classe e divisão, o que permite retomar e conferir a ordem.

O código registra o hash do manifesto, das listas, do código e de cada configuração. O teste foi calculado uma única vez, depois de gravados os registros de seleção, conferindo o hash de cada classificador e checkpoint. As métricas foram recalculadas a partir das previsões salvas.

## Custos

Tempos em GPU T4, somando treino, validação e checkpoint por época:

| Etapa | RETFound | DINOv3 | ViT-L sup. | CNN |
|---|---:|---:|---:|---:|
| Extração (23.850 imagens) | 20 min | 32 min | 7 min* | — |
| Busca linear (13 × 5 C, CPU) | 6 min | 5 min | 3 min | — |
| Ajuste parcial em 10% (6 candidatos) | 144 min | 158 min | — | — |
| Treino do zero (10 candidatos) | — | — | — | 129 min |

\*O ViT rodou logo após o RETFound, na mesma sessão, com as imagens já em cache no disco. Os tempos de extração refletem sobretudo a leitura das imagens e não comparam os modelos entre si.

O pico de memória alocada foi de cerca de 1,2 GiB na extração e 1,5 GiB no ajuste parcial com batch 2. Depois de extraídos os vetores, os classificadores lineares custam minutos em CPU para todas as frações e sementes. O ajuste parcial em uma única fração custa de 25 a 30 vezes mais.

## Resultados (trecho para a seção de resultados ou discussão)

O RETFound congelado obteve o maior macro-F1 entre os modelos congelados em todas as frações: 0,777 com 1% dos rótulos e 0,951 com 100%. Na comparação pareada (mesma amostra e semente), o DINOv3 ficou 1,4 a 2,3 pontos percentuais abaixo, e só 1 dos 13 pares favoreceu o DINOv3. A diferença não aumentou com a redução dos rótulos. Portanto, neste conjunto, a vantagem do modelo especializado é estável, e não específica do regime de poucos dados.

O ViT-L supervisionado teve desempenho praticamente igual ao do DINOv3. Assim, o objetivo de pré-treinamento sobre imagens naturais (supervisionado ou autossupervisionado) importou menos que o domínio do pré-treino.

O ajuste parcial em 10% acrescentou 3,7 p.p. a ambos (RETFound 0,944; DINOv3 0,924) e manteve a ordem entre eles. Com 10% dos rótulos, os modelos ajustados ficaram perto, mas abaixo, dos respectivos modelos congelados com 100% (0,951 e 0,928).

A CNN treinada do zero mostra o valor do pré-treinamento com poucos rótulos: 0,374 em 1% e 0,628 em 5%, contra 0,777 e 0,882 do RETFound. Ela empata em 25% e chega a 0,969 com o treino completo, acima de todos os modelos congelados. Esse resultado tem uma única semente.

Os erros se concentram em CNV↔DRUSEN e DRUSEN/DME→NORMAL. AMD e CSR ficaram próximos de 100% de recall em todos os modelos.

## Limitações

- **Origem e pacientes.** O OCT-C8 não informa a origem por imagem nem identificadores de paciente; a separação por paciente não é garantida. As classes formam dois grupos de aquisição: CNV, DRUSEN, NORMAL e DME em escala de cinza, com o formato do conjunto de Kermany; AMD, CSR, DR e MH em RGB, com tamanhos fixos. Os modelos podem usar a origem como atalho, o que explica o desempenho quase perfeito em parte das classes.
- **Sobreposição com o pré-treino.** O artigo do RETFound atribui 14,8% das imagens OCT do pré-treino a uma base pública. O número (cerca de 109 mil) é compatível com o conjunto de Kermany. A vantagem do RETFound pode, portanto, refletir familiaridade com imagens do próprio OCT-C8, vistas sem rótulos, além da especialização de domínio. Não comprovamos nem descartamos essa sobreposição.
- **Quase duplicatas.** A auditoria removeu só duplicatas exatas. Versões transformadas da mesma imagem podem estar em treino e teste.
- **Comparação não isolada.** Arquitetura, escala, dados e objetivo de pré-treinamento diferem entre os modelos, além da forma de agregação do vetor.
- **Variabilidade.** Três sementes nas frações reduzidas e uma em 100% e na CNN. O desvio entre sementes descreve variação de amostragem e treino, e não é intervalo de confiança. Na CNN, 10% e 25% ainda melhoravam no limite de 30 épocas.
- **Escopo.** Avaliação interna em uma única base; sem teste externo (OCTDL), sem ajuste parcial em 1% e sem ajuste completo.

---

## Tabela LaTeX (macro-F1 no teste)

```latex
\begin{table}[t]
\centering
\caption{Macro-F1 no teste (2.797 imagens). Frações de 1 a 25\%: média $\pm$ desvio-padrão de 3 sementes; 100\% e CNN: uma execução.}
\label{tab:resultados}
\begin{tabular}{lccccc}
\hline
Modelo & 1\% & 5\% & 10\% & 25\% & 100\% \\
\hline
RETFound OCT (congelado)   & \textbf{0,777}$\pm$0,012 & \textbf{0,882}$\pm$0,003 & 0,908$\pm$0,003 & \textbf{0,931}$\pm$0,003 & 0,951 \\
DINOv3 ViT-L (congelado)   & 0,763$\pm$0,010 & 0,862$\pm$0,009 & 0,887$\pm$0,006 & 0,913$\pm$0,005 & 0,928 \\
ViT-L supervisionado       & 0,761$\pm$0,026 & 0,860$\pm$0,007 & 0,884$\pm$0,004 & 0,905$\pm$0,003 & 0,925 \\
ResNet-50 (congelada)      & 0,714$\pm$0,008 & 0,823$\pm$0,006 & 0,852$\pm$0,004 & 0,878$\pm$0,001 & 0,902 \\
CNN do zero                & 0,374 & 0,628 & 0,811 & 0,927 & \textbf{0,969} \\
\hline
RETFound OCT (ajuste parcial) & -- & -- & \textbf{0,944}$\pm$0,002 & -- & -- \\
DINOv3 ViT-L (ajuste parcial) & -- & -- & 0,924$\pm$0,004 & -- & -- \\
\hline
\end{tabular}
\end{table}
```

Figuras sugeridas: `reports/figures/all_models_test_learning_curve.pdf` (curva), `paired_dinov3_minus_retfound.pdf` (diferença pareada), `frozen_vs_partial_ft_retfound_dinov3.pdf` (adaptação) e `recall_per_class_p10.pdf` (erros por classe).
