# Estado da avaliação externa OCTDL

A avaliação externa no OCTDL não tem artefatos neste repositório, nem da parte de Paula nem da de Ana Júlia (que não extraiu vetores do OCTDL). Ela fica **fora dos resultados desta entrega** e deve ser descrita como trabalho futuro. O roteiro abaixo vale para quem retomar a avaliação.

## Para incluir uma avaliação já realizada

- Registrar origem e versão dos dados, número de imagens e pacientes quando disponíveis.
- Documentar a compatibilidade de AMD, DME e NORMAL, e o mapeamento dos rótulos.
- Preservar manifesto externo, IDs, configuração de processamento e revisão do backbone.
- Preservar o classificador de três classes treinado no OCT-C8, escolhido somente na validação OCT-C8.
- Salvar previsões e métricas do mesmo classificador no teste OCT-C8 restrito às três classes e no OCTDL.
- Calcular delta = macro-F1 OCT-C8 (três classes) − macro-F1 OCTDL (três classes). Positivo indica queda externa.
- Registrar que nenhum ajuste foi escolhido pelos rótulos externos e interpretar diferenças de população, rótulos e aquisição.

Se esses artefatos não puderem ser recuperados, marcar a avaliação como não integrada/trabalho futuro no planejamento e no artigo. Não substituir a comparação por um resultado OCT-C8 de oito classes.
