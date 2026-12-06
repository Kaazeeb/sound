# Protocolo de validação acústica e tonal

## O que os testes atuais demonstram

Sinais sintéticos têm F0 conhecido e permitem verificar frequência, sinal da
inclinação, invariância à taxa de amostragem, comportamento em silêncio/ruído,
tratamento de gaps, serialização e erros de configuração. Eles não demonstram
acurácia em fala natural nem eficácia pedagógica. O classificador usa regras
e protótipos, sem treinamento supervisionado nem probabilidade calibrada.

## Corpus de fala real

Reunir gravações com consentimento e licença adequados. Para uma primeira
avaliação, usar sílabas isoladas, pelo menos vários falantes por faixa vocal,
os quatro tons com distribuição equilibrada, vogais/consoantes diversas e
múltiplas repetições. Registrar taxa, microfone, ambiente, falante, sílaba,
realização esperada e qualidade da gravação. Um CSV básico contém:

```csv
path,tone,speaker
audio/s01_ma1.wav,1,s01
audio/s01_ma2.wav,2,s01
audio/s02_ma3.wav,3,s02
audio/s02_ma4.wav,4,s02
```

Cada caminho deve ser único e conter uma sílaba. Caminhos relativos são
resolvidos pela pasta do CSV. O comando aceita 1–4; trate tom neutro, sandhi,
terceiro tom parcial e frases em estudos separados. Não atribua automaticamente
o rótulo lexical à forma acústica esperada em qualquer contexto.

Dois anotadores qualificados devem revisar os rótulos e discordâncias.
Mantenha falantes inteiros no conjunto de teste, sem usá-los para ajustar
limiares. Se usar referência fixa por falante, defina a gravação de calibração
antes de olhar os resultados de teste. Evite gravar modelos e alunos em
ambientes sistematicamente diferentes.

## Medir F0 separadamente da classificação

A identificação tonal só pode ser confiável se a extração de F0 for confiável.
Para um subconjunto, revisar manualmente trajetórias de F0 e fronteiras de voz,
comparando waveform, espectrograma e uma ferramenta independente como Praat.
Documentar quadros sem consenso, voz crepitante e ambiguidades de oitava.

Métricas a calcular sobre a referência anotada:

- erro de vozeamento: falso vozeamento e voz omitida, separadamente;
- erro mediano absoluto em cents nos quadros mutuamente vozeados;
- proporção de erros grosseiros de pitch com limiar pré-definido;
- taxas de erros de oitava e cobertura temporal;
- sensibilidade por F0, duração, ruído, microfone e condição de voz.

O comando `evaluate` atual mede classificação tonal, **não** essas métricas
de F0; não afirmar que uma avaliação por rótulos de tons valida o pitch em cada
quadro. Essa etapa requer referências temporais que não vêm com o repositório.

Há três backends explícitos: `pyin`, `yin` e `praat`. Seus escores de vozeamento
têm semânticas diferentes e não devem ser comparados como probabilidades de
acerto. Praat também pode retornar centros de quadros diferentes. Para medir
acordo entre métodos, alinhar por tempo real dentro de tolerância declarada,
informar cobertura de cada método e não interpolar lacunas longas. Um estimador
independente continua sendo uma comparação, não uma referência de verdade.

## Executar avaliação tonal

```bash
speech-sound-lab evaluate corpus.csv --skip-formants --json avaliacao.json
```

O alvo de cada linha não é passado ao analisador. O relatório contém SHA-256
do manifesto e de cada arquivo, parâmetros, versões, previsões e diagnósticos.
Erros de leitura/processamento são preservados; o processo termina com código
2 se houver algum erro. Corrija a causa e execute novamente, preservando ambos
os relatórios quando fizer comparação auditável.

## Interpretar métricas sem esconder abstenções

| Métrica | Definição |
|---|---|
| Cobertura | Decisões aceitas / todas as gravações |
| Acurácia geral | Decisões corretas / todas as gravações |
| Acurácia aceita | Decisões corretas / decisões aceitas |
| Recall de um tom | Acertos desse tom / todos os exemplos desse tom |
| Precisão de um tom | Acertos desse tom / previsões desse tom |

Abstenções e arquivos com erro reduzem acurácia geral e recall. Acurácia
aceita pode crescer quando o sistema recusa mais exemplos; sempre informar
cobertura junto. Quando não há decisões aceitas, acurácia aceita é `null`,
não 0 nem 100%. A matriz inclui colunas `abstain` e `error`.
Há métricas por falante; a média macro de recall ignora apenas classes sem
nenhum exemplo de referência, com suporte publicado por classe.

O relatório não calcula intervalos de confiança. Para divulgação de resultados,
usar reamostragem por falante (não por quadro), relatar distribuição entre
falantes e comparar modelos no mesmo conjunto. Não selecionar o melhor limiar
no conjunto final de teste.

## Gates para uma versão validada

Antes da coleta, definir metas de erro de F0, cobertura e desempenho por tom,
compatíveis com o uso pedagógico. Aprovar apenas se todas forem satisfeitas em
falantes não vistos e se grupos de voz específicos não estiverem sendo
sistematicamente recusados. Escolher números após observar o teste introduz
viés; este projeto não inventa metas de acurácia atingidas.

Inspecionar manualmente exemplos de confusão T2/T3, voz crepitante, clipping,
ruído tonal, frases e casos recusados. Comparar uma versão nova com a anterior
sem mudar arquivos, rótulos ou protocolo. Registrar mudanças de parâmetros e
dependências. Publicar limitações junto das métricas.
