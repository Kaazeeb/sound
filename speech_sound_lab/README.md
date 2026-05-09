# Speech Sound Lab GUI

Software simples, técnico e local para gravar e analisar áudio de fala.

O objetivo é medir indicadores acústicos objetivos que são úteis para treino de pronúncia, especialmente quando você quer inspecionar tons, duração, intensidade, aspiração/VOT e qualidade vocálica. O programa não tenta dizer se uma pronúncia está "correta"; ele expõe medições para você interpretar.

## Indicadores implementados

- **Duração** do áudio analisado, depois de corte opcional de silêncio.
- **F0 / pitch** por quadro usando `librosa.yin` por padrão. Também há opção `pyin` na GUI, mais conservadora, mas bem mais lenta.
- **F0 relativo em semitons**, normalizado pela mediana da própria gravação.
- **Resumo do contorno de F0**: F0 inicial/final, diferença início→fim, range, inclinação linear, percentual vozeado.
- **Intensidade relativa** via RMS em dB relativo ao maior RMS do próprio áudio.
- **Espectrograma** em dB.
- **Formantes F1/F2/F3** da região vocálica selecionada.
  - Usa ``praat-parselmouth` se estiver instalado.
  - Usa LPC interno como fallback se Parselmouth não estiver disponível.
- **VOT manual**: você marca `burst` e `voicing onset` no gráfico, e o app calcula a diferença em ms.
- **Exportação** de relatório JSON, séries temporais CSV e gráfico PNG.

## Instalação

Recomendado: Python 3.10, 3.11 ou 3.12.

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows PowerShell/CMD

pip install --upgrade pip
pip install -r requirements.txt
```

Opcional, mas recomendado para formantes mais confiáveis:

```bash
pip install -r requirements-optional.txt
```

Em Linux, o `sounddevice` pode precisar de PortAudio instalado no sistema:

```bash
sudo apt-get install portaudio19-dev
```

## Execução

Na pasta do projeto:

```bash
python -m acoustic_lab_gui
```

Ou:

```bash
python run_app.py
```

## Fluxo básico de uso

1. Abra o programa.
2. Clique em **Record** para gravar ou **Load WAV/Audio** para abrir um arquivo.
3. Clique em **Analyze**.
4. Observe:
   - contorno de F0 no gráfico inferior;
   - espectrograma no gráfico central;
   - resumo numérico no painel direito.
5. Para formantes, ajuste `Vowel start` e `Vowel end` ou marque a região pelo clique no gráfico.
6. Para VOT, selecione o modo de clique `burst` e clique no início da soltura consonantal; depois selecione `voicing onset` e clique no início do vozeamento. O app calcula `VOT ms`.
7. Use **Export CSV**, **Export JSON** ou **Save Plot PNG**.

## Sugestões para treino de tons

Para tons isolados, priorize:

- `f0_start_rel_st`
- `f0_end_rel_st`
- `f0_delta_start_end_st`
- `f0_slope_st_per_s`
- `f0_range_st`
- gráfico do contorno de F0 relativo

Como o F0 é normalizado em semitons relativos à sua própria mediana, a comparação fica menos dependente de voz masculina/feminina ou de pitch absoluto.

## Sugestões para treino de aspiração

Para pares como `ba/pa`, `da/ta`, `ga/ka`, `ji/qi`, `zhi/chi`, `zi/ci`:

1. Grave uma sílaba isolada.
2. Analise.
3. Marque o `burst` no espectrograma/waveform.
4. Marque o `voicing onset`, ou use **Auto voice onset after burst** como ponto inicial e ajuste manualmente.
5. Compare o VOT entre a versão aspirada e não aspirada.

## Limitações técnicas importantes

- Microfone comum não mede posição da língua nem fluxo de ar diretamente; ele mede efeitos acústicos.
- F0 pode errar com ruído, voz muito baixa, creaky voice, fricativas ou trechos não vozeados.
- Formantes dependem muito da região vocálica escolhida e da configuração `max formant Hz`.
- VOT totalmente automático é frágil; por isso o app usa marcação manual assistida.
- Intensidade é relativa ao arquivo, não SPL absoluto calibrado.

## Estrutura

```text
speech_sound_lab/
  acoustic_lab_gui/
    __init__.py
    __main__.py
    app.py
    analysis.py
    audio_io.py
    plotting.py
    utils.py
  tests/
    test_analysis_synthetic.py
  requirements.txt
  requirements-optional.txt
  run_app.py
  README.md
  pyproject.toml
```

## Teste rápido sem GUI

```bash
python -m pytest tests
```

O teste cria um som sintético com F0 ascendente e verifica se o analisador extrai um contorno ascendente.
