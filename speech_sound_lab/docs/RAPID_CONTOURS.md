# Contornos rápidos com F0 conhecido

Este ensaio verificou o processamento de sinais curtos antes de escolher Praat
como backend padrão. **É um teste sintético de DSP e configuração; não mede
acurácia em mandarim nem constitui avaliação independente de fala natural.**

## Reprodução

Na pasta `speech_sound_lab`, com as dependências do projeto instaladas:

```bash
python scripts/benchmark_rapid_contours.py --output rapid_contour_benchmark.json
```

O [script incluído](../scripts/benchmark_rapid_contours.py) executa explicitamente
`pyin`, `praat` e `yin`. O JSON completo contém parâmetros, versões, SHA-256 dos
módulos, resultados por caso e agregados. Um erro de backend fica no relatório
e faz o comando terminar com código 1. O CI executa o mesmo script e conserva
o JSON como artefato. O [resumo local](rapid_contour_benchmark_summary.json)
registra a execução desta revisão.

## Sinais e critérios

A grade fixa tem 36 sinais: durações de 0,20, 0,30 e 0,60 segundo; F0 de base de
110, 200 e 330 Hz; e quatro formas em semitons: nivelada, subida de 7 semitons,
descida-subida e queda de 10 semitons. A forma descendente-ascendente usa os
pontos relativos `[2, -4, 2]`, com mínimo em 42% da duração. Os sinais são
gerados a 16 kHz integrando a frequência instantânea, com segundo harmônico
mais forte que o fundamental e rampas de amplitude de 10 ms nas extremidades.

O erro de F0 é calculado no centro temporal real dos quadros de cada estimador,
excluindo os primeiros e últimos 40 ms. Não se ajusta um deslocamento de tempo
para aproximar a referência. Quadros sem F0 continuam no denominador do erro
total. Cada duração tem 12 casos; os números abaixo são médias por caso.

## Resultado local

Ambiente: Windows / Python 3.14.0; versões exatas no JSON. Nenhum dos 108
processamentos (36 sinais × 3 métodos) apresentou erro de execução.

| Duração | Método | Quadros vozeados retidos | Média das medianas de erro, cents | Erro >50 cents ou F0 ausente | Formas aceitas/esperadas |
|---|---|---:|---:|---:|---:|
| 0,20 s | Praat | 100% | 0,743 | 0% | 12/12 |
| 0,20 s | pYIN | 76,9% | 15,517 | 26,9% | 8/12 |
| 0,20 s | YIN | 100% | 7,156 | 3,85% | 12/12 |
| 0,30 s | Praat | 100% | 0,294 | 0% | 12/12 |
| 0,30 s | pYIN | 100% | 4,019 | 0,36% | 12/12 |
| 0,30 s | YIN | 100% | 3,328 | 0,36% | 12/12 |
| 0,60 s | Praat | 100% | 0,078 | 0% | 12/12 |
| 0,60 s | pYIN | 100% | 2,818 | 0% | 12/12 |
| 0,60 s | YIN | 100% | 1,886 | 0% | 12/12 |

Todos os rótulos sintéticos aceitos coincidiram com a forma gerada; pYIN se
absteve em quatro casos de 0,20 s. A pequena média das medianas não é um limite
máximo de erro. Um semitom equivale a 100 cents.

Esse ensaio isola rapidez/duração, frequência e estrutura harmônica. Ele não
simula articulação, formantes variáveis, creaky voice, ruído de microfone,
reverberação, sandhi ou coarticulação. A escolha do backend usou estes
resultados, portanto não se apresenta a tabela como teste cego de um modelo
treinado. O [ensaio com áudio real](REAL_AUDIO_SMOKE.md) registra separadamente
as abstenções e limitações observadas em gravações naturais.
