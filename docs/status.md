# Acompanhamento


| Tarefa | Responsável | Estado |
|---|---|---|
| Auditoria, seleção de dados e listas | Paula | Manifesto de 23.850 imagens (`80d6eedc…103d`), listas aninhadas por semente |
| Procedência dos dados e pré-treinamento | Ana Júlia | `docs/data_provenance.md`: dois grupos de aquisição, indício de Kermany no pré-treino do RETFound |
| DINOv3 e ResNet-50 congelados | Paula | 26 seleções lineares e avaliações no teste |
| DINOv3 ajuste parcial 10% | Paula | 6 candidatos, 3 selecionados e avaliados no teste |
| RETFound OCT e ViT-L supervisionado congelados | Ana Júlia | 26 seleções lineares e avaliações no teste |
| RETFound ajuste parcial 10% | Ana Júlia | 6 candidatos, 3 selecionados (3e-5) e avaliados no teste |
| CNN do zero | Ana Júlia | 5 frações, semente 17; 10 candidatos, 5 avaliados no teste |
| Verificação dos testes | Ambas | Métricas recalculadas a partir das previsões (Paula: 29; Ana: 34 de teste + validação) |
| Consolidação dos cinco modelos | Ana Júlia | `scripts/analise_todos_modelos.py`: 63 avaliações, comparações pareadas, recall por classe, confusões, custos e 78 figuras |
| Interpretação | Ambas | `reports/interpretation.md` (Paula) e `reports/interpretation_ana.md` (comparação completa) |
