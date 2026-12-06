# Ensaio com áudio real — 6 de dezembro de 2026

**O backend Praat final processou os 35 arquivos sem erro de execução e aceitou
13 formas de contorno, com 10 resultados ambíguos e 12 insuficientes.** A
cobertura de decisões foi 37,1%, contra 11,4% com pYIN e 5,7% com YIN no mesmo
conjunto. O ganho de cobertura e a validação adicional com F0 conhecido
sustentaram a escolha de Praat como padrão para medição de F0. Ainda não há
validação de reconhecimento tonal em fala natural: formas acústicas aceitas
não equivalem a tons lexicais corretamente identificados.

## Amostra e procedência

Foram usados os arquivos `a`, `ai`, `an`, `ang`, `ao`, `ba` e `bai`, cada um com
os rótulos de origem 1–5, do corpus público
[Yali-Voice, revisão fixada](https://huggingface.co/datasets/real-ssb22/yali-voice/tree/faf0bd8a1e121243d3ad3a5b380136787c018233/wav-syllables).
São 35 WAV mono de 44,1 kHz, com duração aproximada de 0,130 a 0,306 segundo,
representando **uma voz gravada**, Cheng Ya Li. Nenhum arquivo foi excluído
após observar o resultado.

O [cartão do corpus](https://huggingface.co/datasets/real-ssb22/yali-voice/blob/faf0bd8a1e121243d3ad3a5b380136787c018233/README.md)
informa que os segmentos foram extraídos de gravações em contexto, que T1 teve
ajuste de pitch e que T3 é a realização parcial, ou *half third tone*. T5 é
neutro. Portanto, os rótulos de origem **não são referência anotada das quatro
formas canônicas isoladas** implementadas pelo classificador. Não calculamos
acurácia de reconhecimento tonal com esses rótulos. A licença dos áudios é
GPL-3.0-ou-posterior; os WAV não estão redistribuídos neste repositório.

A revisão do corpus é `faf0bd8a1e121243d3ad3a5b380136787c018233`. Os SHA-256 de
cada entrada, dos módulos usados e as métricas individuais estão no
[resumo JSON derivado](real_audio_smoke_summary.json). Não houve ajuste dos
limiares ou dos protótipos para acertar estes 35 rótulos.

## Procedimento

O pipeline final usou `AnalysisParams(pitch_method="praat",
analyze_formants=False)` com os demais padrões: faixa de 60–500 Hz, análise a
16 kHz, corte opcional de silêncio e filtros de energia. A grade temporal é a
grade nativa de Praat, com passo de 10 ms e janela efetiva de 50 ms para o piso
de 60 Hz. A janela RMS de 64 ms é distinta da janela de pitch. O critério de
vozeamento é o nativo de Praat; os limiares adicionais de pYIN não são aplicados
a esse backend. O rótulo de origem não foi fornecido à análise.

Também foram processadas as variantes `pitch_method="pyin"` e `"yin"`, com
janela de 1.024 amostras e passo de 160 amostras a 16 kHz. Nelas, a periodicidade
mínima foi 0,65; pYIN ainda exigiu probabilidade de quadro de pelo menos 0,1.
Os parâmetros completos dos métodos estão no JSON.

Um segundo processamento usou `Sound.to_pitch_ac` do Parselmouth 0.4.7 / Praat
6.1.38, com passo de 10 ms, faixa de 60–500 Hz, limiar de silêncio 0,03, limiar
de vozeamento 0,45 e demais custos explicitados no JSON. Essa versão embutida
oferece **autocorrelação bruta**, não a autocorrelação filtrada das versões mais
recentes do Praat. Em relação a pYIN, essa chamada fornece outro estimador,
embora nenhum seja verdade de referência. Em relação ao novo backend Praat do
aplicativo, ela usa **o mesmo algoritmo e biblioteca**: a comparação verifica
integração e pré-processamento, não oferece evidência independente de acurácia.

Ambiente: Windows, Python 3.14.0, NumPy 2.5.5, SciPy 1.18.1, librosa 1.0.1 e
soundfile 0.14.0. O teste não exerceu microfone, formantes ou VOT.

## Resultado do pipeline padrão Praat

| Rótulo de origem | Arquivos | Forma aceita | Insuficientes | Ambíguos |
|---|---:|---|---:|---:|
| T1, pitch ajustado no corpus | 7 | 4 nivelados | 0 | 3 |
| T2, extraído de contexto | 7 | 1 ascendente | 1 | 5 |
| T3 parcial | 7 | 1 descendente | 4 | 2 |
| T4, extraído de contexto | 7 | 7 descendentes | 0 | 0 |
| T5 neutro | 7 | nenhuma | 7 | 0 |
| Total | 35 | 13 | 12 | 10 |

A cobertura de decisões foi **37,1%**. Isso é cobertura neste conjunto, não
acurácia. A forma descendente aceita em T3 parcial ilustra por que não se deve
interpretar uma forma compatível com T4 como diagnóstico universal do tom
lexical. O pYIN aceitou 4 formas, com 29 insuficientes e 2 ambíguas; YIN aceitou
2 formas, com 28 insuficientes e 5 ambíguas. Todos os métodos processaram os
35 arquivos sem exceções.

A chamada direta de Praat, sobre o áudio original sem o pré-processamento do
aplicativo, resultou em 14 formas aceitas. A diferença para 13 no aplicativo
é um resultado de integração/seleção de quadros, não uma comparação de acurácia
entre algoritmos independentes.

## Comparação independente pYIN × Praat direto

Esta seção diz respeito à alternativa pYIN, não mede a acurácia do backend
Praat que passou a ser o padrão.

Os quadros foram pareados por tempo no arquivo original, com distância máxima
de 5,001 ms. Não se interpolou F0 ausente. Houve 708 pares temporais:

| Decisão de vozeamento | Quadros |
|---|---:|
| Ambos retornaram F0 | 217 |
| Apenas Praat retornou F0 | 338 |
| Apenas o pipeline pYIN retornou F0 | 17 |
| Nenhum retornou F0 | 136 |

Somente **217/708 quadros**, distribuídos por 23 dos 35 arquivos, entraram na
comparação de frequência. Nesses quadros, a diferença absoluta mediana foi
**5,71 cents**, o percentil 95 foi **58,97 cents** e **94,47%** ficaram a até
50 cents de diferença. Não houve diferença superior a 200 cents no subconjunto
compartilhado. Um semitom corresponde a 100 cents.

Essas estatísticas são condicionais à aceitação por ambos os estimadores.
Elas não demonstram baixo erro nos 491 pares restantes, não são acurácia de F0
e não demonstram que qualquer um dos estimadores esteja correto. Em especial,
excluir os muitos quadros recusados favorece as estatísticas de concordância.

## Limitações expostas e próximos testes

O principal problema do caminho pYIN foi a perda de cobertura em contornos
rápidos e segmentos curtos. Em `a4.wav`, o pYIN bruto marcou 20 quadros como vozeados, mas
apenas um sobreviveu aos critérios adicionais; a probabilidade mediana dos
quadros brutos foi aproximadamente 0,010 e a periodicidade mediana, 0,459.
Em `ai4.wav`, o próprio pYIN bruto não encontrou quadros vozeados. Portanto,
há limitações tanto do estimador quanto dos critérios posteriores; afrouxar um
único limiar não resolve todos os casos. O backend Praat recuperou contornos
nesses exemplos, mantendo os critérios nativos de vozeamento.

O [benchmark de contornos rápidos com F0 conhecido](RAPID_CONTOURS.md) também
foi executado antes da escolha do novo padrão. Nele, Praat preservou o
vozeamento e ficou dentro de 50 cents em todos os quadros avaliados dos 36
sinais. Isso é validação de processamento sintético, não acurácia de fala
natural. Os limiares do classificador tonal permaneceram inalterados.

Uma inspeção automática também sinalizou possível salto de oitava na trilha
Praat de `ao3.wav`. Isso reforça que uma comparação entre dois algoritmos não
substitui revisão especializada dos pulsos/F0.

O próximo critério de qualidade deve incluir fala natural isolada de vários
falantes, contornos rápidos com F0 conhecido e uma referência de F0 revisada
manualmente. Convém comparar configurações e estimadores em dados de
desenvolvimento separados dos dados finais de teste, medindo conjuntamente
perda de vozeamento, falsos positivos e erro de frequência. O módulo atual
permanece útil para inspeção acústica com abstenção explícita; este ensaio
**não autoriza alegar identificação tonal robusta de fala natural**.
