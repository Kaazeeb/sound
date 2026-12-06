# Comparação sintética com a versão original

Execução local em 6 de dezembro de 2026, Windows, versão 0.2.0. O maior ganho
nesta bateria foi rejeitar F0 espúrio em sinais sem vozeamento. O novo padrão
Praat também reduziu o erro numérico nos sinais construídos. Isso não ocorreu
em todas as alternativas: o pYIN apresentou erro maior que o YIN original na
média das medianas, embora pequeno. Os resultados incluem essa diferença.

**Esta é uma bateria de regressão de engenharia, não uma estimativa de acurácia
em mandarim, nem um conjunto independente reservado para validação.** Não
contém falantes, microfones, sotaques ou anotações fonéticas reais. Os resultados
não demonstram uma taxa de acerto para a pronúncia de uma pessoa.

## Resultados observados

São médias aritméticas das métricas de cada caso elegível; não são porcentagens
obtidas juntando todos os quadros. Um semitom corresponde a 100 cents.

| Métrica | Original YIN | Atual Praat (padrão) | Atual pYIN | Atual YIN |
|---|---:|---:|---:|---:|
| Casos processados sem exceção | 50/50 | 50/50 | 50/50 | 50/50 |
| Falso vozeamento nos seis casos inteiramente não vozeados | 79,798% | 0% | 0% | 0% |
| Cobertura do F0 nos interiores vozeados avaliados | 100% | 100% | 100% | 100% |
| Média das medianas do erro absoluto de F0 | 1,008 cents | 0,172 cents | 2,408 cents | 1,292 cents |
| Média da taxa de F0 ausente ou com erro acima de 50 cents | 0,0858% | 0% | 0% | 0% |
| Formas canônicas construídas identificadas | Não implementado | 8/8 | 8/8 | 8/8 |

O YIN original já estima bem a frequência de sinais periódicos simples. Sua
principal falha nesta comparação foi atribuir F0 a ruído e a deslocamento DC.
Nas três configurações atuais, os seis controles negativos produziram F0
ausente e nenhuma decisão tonal. Isso não garante rejeição de música, zumbido
periódico ou de todos os ruídos possíveis.

O pYIN usa uma grade discreta de frequência; sua resolução padrão é 0,1 semitom.
Consequentemente, não se deve esperar que ele vença a interpolação do YIN em
erro subcent para uma senoide limpa. A escolha do padrão considera também o
rastreamento temporal, a cobertura de sílabas rápidas e a rejeição de quadros
inadequados. A resolução e as
saídas são descritas na [documentação oficial do pYIN](https://librosa.org/doc/1.0.1/api/generated/librosa.pyin.html).

## Controles negativos e transições

| Entrada não vozeada | Falso vozeamento original | Atual Praat | Atual pYIN | Atual YIN |
|---|---:|---:|---:|---:|
| Silêncio digital | 0% | 0% | 0% | 0% |
| Deslocamento DC constante | 98,485% | 0% | 0% | 0% |
| Ruído branco | 100% | 0% | 0% | 0% |
| Ruído colorido por filtro AR | 80,303% | 0% | 0% | 0% |
| Ruído filtrado passa-altas | 100% | 0% | 0% | 0% |
| Ruído branco de nível muito baixo | 100% | 0% | 0% | 0% |

Dois outros sinais intercalam 300 ms de silêncio entre duas regiões periódicas.
Esse intervalo é avaliado incluindo os quadros próximos às transições:

| Taxa de amostragem do arquivo | Original | Atual Praat | Atual pYIN | Atual YIN |
|---|---:|---:|---:|---:|
| 16 kHz: fração do intervalo marcada como vozeada | 36,667% | 0% | 6,667% | 16,667% |
| 48 kHz: fração do intervalo marcada como vozeada | 12,222% | 0% | 6,667% | 16,667% |

O Praat não marcou quadros vozeados dentro desses dois intervalos; isso não
estabelece precisão de VOT em fala real. O pYIN ainda marca aproximadamente
20 ms dos 300 ms de silêncio como
vozeados, junto às bordas. Janelas centradas misturam amostras dos dois lados
da transição; passo de 10 ms não equivale a precisão de 10 ms para VOT. As três
configurações atuais recusam uma classificação tonal única nesses sinais
fragmentados. O YIN opcional também não supera o original em toda métrica de
borda: a tabela mostra a piora no caso de 48 kHz.

## Como a comparação foi feita

O script `scripts/benchmark_core.py` carrega `analysis.py` e `utils.py` do
commit original `d946249` em um diretório temporário. O código de pitch
original não é modificado. A extração de formantes é desativada nas quatro
configurações para isolar o processamento de F0, e `trim_silence=False` é usado
em todas para manter o mesmo eixo temporal. Os demais parâmetros de pitch
permanecem nos padrões de cada versão ou método.

- Original: YIN, janela de 2048 amostras e passo de 160 amostras na taxa do
  arquivo. Assim, a duração da janela e do passo muda conforme a amostragem.
- Atual pYIN ou YIN: análise a no máximo 16 kHz, janela equivalente a 1024
  amostras a 16 kHz e passo de 10 ms. A janela mínima cobre três períodos em
  `fmin`; nesta bateria o padrão de 64 ms já atende à condição.
- Atual Praat: `Sound.to_pitch_ac`, autocorrelação corrigida pela janela e
  seleção temporal nativa. A janela de pitch é `3/fmin` (50 ms aqui), e o
  passo solicitado é 10 ms. Os tempos nativos são preservados; o RMS de 64 ms
  é calculado nesses centros, sem interpolar ou completar F0. Os limiares
  nativos são silêncio 0,03 e vozeamento 0,45; custos de oitava 0,01, salto
  de oitava 0,35 e transição vozeado/não vozeado 0,14. Não se aplica o filtro
  adicional de correlação bruta usado nas alternativas YIN.
- Frequência permitida: 60–500 Hz nas quatro configurações. Os métodos atuais
  verificam energia absoluta e relativa. pYIN/YIN também verificam
  periodicidade bruta; o YIN exige um pico próximo ao período proposto.
- Os 50 sinais são: 30 combinações harmônicas de cinco taxas de amostragem,
  três F0s e sinal limpo/SNR de 20 dB; oito contornos canônicos; quatro casos
  sem componente na fundamental; seis controles negativos; dois casos com
  intervalo de silêncio. As sementes aleatórias são fixas no script.
- As taxas são 8, 16, 22,05, 44,1 e 48 kHz. As frequências estacionárias
  principais são 75, 180 e 360 Hz. Os testes de fundamental ausente usam 100
  e 220 Hz, com harmônicos que preservam o período comum.
- Para erro e cobertura de F0, só entram quadros cujo centro possui uma
  vizinhança de 60 ms antes e depois inteiramente vozeada na referência
  sintética. Portanto, a cobertura de 100% da tabela **não** inclui ataques,
  finais ou fronteiras consonantais. O erro em cents só considera quadros
  aceitos; a métrica de erro total também conta F0 ausente.
- Falso vozeamento considera todos os quadros de referência não vozeados.
  A porcentagem principal usa apenas os seis sinais inteiramente não
  vozeados; os intervalos dos sinais mistos aparecem separadamente acima.
- Os oito acertos de forma correspondem aos quatro desenhos canônicos em
  duas taxas de amostragem. Não incluem sandhi, tom neutro, fala encadeada,
  terceiro tom contextual ou avaliações humanas de pronúncia.

Não foram produzidos intervalos de confiança: poucas formas determinísticas
não representam uma amostra aleatória da fala humana. A validação necessária
com gravações rotuladas e separação de falantes está descrita em
`docs/VALIDATION.md`.

## Reproduzir e auditar

Em um checkout Git com o histórico original e o projeto instalado:

```bash
cd speech_sound_lab
python scripts/benchmark_core.py --output benchmark_core_results.json
python scripts/benchmark_rapid_contours.py --output rapid_contour_benchmark.json
```

Um clone raso precisa obter o histórico (`git fetch --unshallow`). O JSON
contém resultados dos 200 pares sinal/método, avisos do backend, metodologia
e versões. A CI executa a mesma comparação em Ubuntu/Python 3.12 e publica
o artefato `synthetic-dsp-benchmark`, com retenção de 30 dias. Os números desta
página são da execução local; o artefato identifica sua própria execução.

A segunda execução usa 36 contornos de 0,20, 0,30 e 0,60 segundos, com F0
instantâneo conhecido, e preserva quadros ausentes como erros. Ela cobre
mudanças rápidas que a bateria principal, de sinais mais longos, pode não
revelar. Seu JSON é incluído no mesmo artefato da CI; os resultados e a análise
das gravações reais estão em `docs/REAL_AUDIO_SMOKE.md`.

Ambiente local medido: Python 3.14.0, NumPy 2.5.5, SciPy 1.18.1, librosa 1.0.1,
pandas 3.1.2, soundfile 0.14.0, numba 0.68.1 e praat-parselmouth 0.4.7, que
incorpora o Praat 6.1.38. Este backend usa autocorrelação **raw**, não o método
mais recente de autocorrelação filtrada do aplicativo Praat. A distinção está
na [documentação oficial do Praat](https://www.fon.hum.uva.nl/praat/manual/pitch_analysis_by_raw_autocorrelation.html).
Mudanças de versão podem alterar resultados numéricos; consulte o JSON de
cada execução para a proveniência.
