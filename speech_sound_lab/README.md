# Speech Sound Lab 0.3

Análise acústica local de fala, com foco no contorno de frequência fundamental
(F0) e no estudo dos tons do mandarim. Inclui API Python, linha de comando,
comparação com uma gravação de referência e a interface gráfica existente.
O estimador padrão de F0 é Praat; pYIN e YIN permanecem disponíveis.

A versão 0.3 adiciona uma janela de **frequência em tempo real**, com microfone,
F0 em Hz, nível de entrada e gráfico contínuo dos últimos oito segundos.

**O resultado tonal é uma hipótese acústica conservadora para uma sílaba
isolada.** O aplicativo pode se abster. Ele não reconhece palavras, não verifica
pronúncia completa e ainda não tem acurácia demonstrada em um corpus independente
de falantes. Testes sintéticos verificam o processamento, não substituem essa
validação.

## Instalação

Na pasta `speech_sound_lab`, use Python 3.10 ou superior. Python 3.12 é uma opção
conservadora para compatibilidade com bibliotecas de áudio. Crie um ambiente:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install ".[gui,dev]"
```

Em Linux/macOS, ative com `source .venv/bin/activate`. A instalação mínima,
sem GUI nem acesso ao microfone, é `python -m pip install .`.
Praat/Parselmouth agora faz parte da instalação principal, para permitir
comparação independente de pitch e análise de formantes. O extra `.[praat]`
continua aceito por compatibilidade com comandos antigos.
`pip install -r requirements.txt` continua instalando o aplicativo com GUI.
Tkinter deve estar disponível na instalação do Python para a interface.
Em alguns sistemas Linux, instale também Tk e PortAudio pelo gerenciador do sistema.

## Frequência em tempo real

Na interface, clique **Frequência em tempo real…**, escolha o microfone e
clique **Iniciar**. A janela abre parada; **Parar** ou fechar a janela encerra
a captura. Se o aplicativo estava aberto durante a atualização, reabra-o.
Também é possível abrir só o monitor:

```bash
speech-sound-lab live
speech-sound-lab live --fmin 75 --fmax 650
```

O monitor mede a frequência fundamental da voz, com lacunas em trechos sem
vozeamento confiável. A medição é local, não salva uma gravação e não classifica
tons em tempo real. Existe atraso de captura, análise e desenho do gráfico.
Consulte [uso e funcionamento do monitor](docs/LIVE_PITCH.md).

## Análise sem GUI

```bash
speech-sound-lab analyze minha_silaba.wav --expected-tone 2 --json relatorio.json --csv quadros.csv
speech-sound-lab analyze minha_silaba.wav --reference-audio modelo.wav --skip-formants
speech-sound-lab analyze minha_silaba.wav --pitch-method praat --skip-formants
speech-sound-lab analyze trecho.wav --no-trim --tone-start 0.25 --tone-end 0.95
```

A alternativa sem usar o executável instalado é
`python -m acoustic_lab_gui.cli analyze minha_silaba.wav`.
Sem `--json`, o relatório JSON vai para stdout. Arquivos WAV e FLAC são boas
opções; os formatos efetivamente suportados dependem do libsndfile instalado.
O processamento é local e não envia áudio para serviços externos.

Opções principais:

| Opção | Uso |
|---|---|
| `--pitch-method pyin` | Alternativa de rastreamento probabilístico de F0, mais lenta |
| `--pitch-method yin` | Alternativa rápida, com filtro de periodicidade e energia |
| `--pitch-method praat` | Padrão: autocorrelação nativa do Praat, com decisão de vozeamento própria |
| `--fmin 60 --fmax 500` | Faixa de F0 em Hz; ajuste à voz e inspecione avisos de borda |
| `--expected-tone 1..5` | Alvo de estudo; não força a classificação observada |
| `--reference-hz 180` | Referência fixa de F0 para semitons entre sessões |
| `--reference-audio modelo.wav` | Diferença de forma, registro e duração para uma sílaba modelo |
| `--no-trim` | Preserva os silêncios inicial e final |
| `--tone-start / --tone-end` | Delimita uma sílaba, em segundos do áudio após corte opcional |
| `--skip-formants` | Desativa a análise secundária de formantes |

Use `--no-trim` quando seus marcadores forem coordenadas do arquivo original.
Sem isso, some `trim_offset_s` para converter coordenadas analisadas em
coordenadas de origem. O CSV já inclui as duas: `time_s` e `source_time_s`.
Na comparação, a seleção tonal vale para sua gravação; o arquivo modelo deve
conter uma única sílaba completa.

A primeira chamada de pYIN pode demorar por causa de importação/compilação do
Numba. O programa limita arquivos a 120 segundos por padrão; o uso recomendado
é uma sílaba por análise. Na API, `max_duration_s` permite um limite explícito
de até 3600 segundos. Isso não transforma a classificação em análise de frases.
Há também um limite independente de **12 milhões de amostras de origem**, somadas
entre canais, verificado antes da conversão. Aumentar o limite de duração não
remove esse limite de memória; arquivos multicanal ou em taxas altas podem
atingi-lo antes do limite de segundos.

## O que mudou tecnicamente

- Praat passou a ser o padrão após comparação de cobertura em contornos rápidos.
  Ele usa decisão nativa de vozeamento e filtros de energia. pYIN e YIN usam
  também verificação de periodicidade; silêncio e ruído não recebem
  automaticamente um F0 confiável.
- A análise de pitch usa até 16 kHz com reamostragem antialiasing. Janelas e passos
  mantêm a duração temporal entre arquivos de 8, 16, 44,1 ou 48 kHz.
- O espectrograma usa uma cópia a no máximo 24 kHz e até 4001 colunas temporais
  para limitar memória de visualização. Essa redução visual não reduz os quadros
  de pitch nem altera o áudio reproduzido ou a taxa usada para formantes.
- A janela é ampliada quando necessário para conter pelo menos três períodos
  na frequência mínima. Não há redução silenciosa que inviabilize vozes graves.
- Entrada, parâmetros, limites temporais e valores não finitos são validados.
  Uma falha do estimador é informada como erro, não como “sem voz”.
- Há diagnóstico de clipping, ausência de voz, proximidade dos limites de F0
  e saltos grandes que podem indicar erros de oitava.
- O módulo tonal usa F0 em semitons, características robustas do contorno e
  recusa decisões sem evidência suficiente. Não interpola através de lacunas longas.
- Relatórios registram parâmetros, versões das bibliotecas, SHA-256 do arquivo na CLI,
  origem temporal, método de confiança e valores ausentes como JSON `null`.
- Toda análise exportada também identifica o áudio mono efetivamente recebido
  pelo motor, mesmo quando vem do gravador/GUI: `input_waveform.sha256` inclui
  amostras float32 em ordem little-endian, taxa e contagem de amostras. É separado
  de `source.sha256`, que identifica os bytes do arquivo quando disponível.
- A avaliação de corpus mantém erros e abstenções no denominador; não infla
  acurácia descartando gravações difíceis.

A decisão de usar Praat considera 36 contornos sintéticos rápidos: houve
cobertura completa nos interiores avaliados, sem F0 ausente ou erro acima de
50 cents, excluindo os primeiros/últimos 40 ms. Em 35 segmentos reais curtos de
uma única voz, Praat permitiu 13 decisões de forma, contra quatro com pYIN.
**As outras 22 gravações continuaram inconclusivas.** Essa cobertura de formas
não mede acurácia lexical: a amostra inclui T3 parcial, tom neutro e trechos
extraídos de contexto. Os [resultados do ensaio real](docs/REAL_AUDIO_SMOKE.md)
e o [protocolo de validação](docs/VALIDATION.md) descrevem os limites.

A [revisão técnica](docs/TECHNICAL_REVIEW.md) detalha os problemas encontrados
e as decisões. O [protocolo de validação](docs/VALIDATION.md) explica como medir
desempenho em fala real.

## Interpretando os resultados

`tone_analysis.predicted_tone` contém 1, 2, 3 ou 4 quando existe uma decisão
aceita; `null` significa abstenção. `candidate_tone` é apenas a hipótese mais
próxima e não deve substituir uma abstenção. Leia `status`, `reasons`,
`warnings` e `feedback`.

O contorno de T1 é aproximadamente nivelado; T2 sobe; a realização completa
isolada de T3 pode descer e subir; T4 cai. Essa descrição não basta para
reconhecer todos os tons da fala natural. T3 frequentemente tem outras
realizações, o tom neutro depende de contexto, e coarticulação, foco e sandhi
alteram os contornos. O programa não infere tom lexical subjacente em frases.
Normalizar pela mediana de cada gravação preserva forma e remove parte do
registro; uma referência fixa de falante ajuda a comparar sessões, mas não
calibra sozinha o alcance tonal completo.

`voiced_prob` do pYIN é uma estimativa de vozeamento por quadro anterior à
decodificação temporal. Não é probabilidade de F0 correto nem de tom correto.
No modo YIN, o campo compatível contém periodicidade medida; o relatório
rotula explicitamente essa diferença. No modo Praat, ele contém a força de
autocorrelação do candidato escolhido, também sem interpretação probabilística.
O Praat usa sua decisão nativa de vozeamento e seus centros de quadros; as
coordenadas não são deslocadas para fingir coincidência com os quadros do pYIN.
Por isso, compare métodos usando os tempos exportados e a cobertura observada.
Distâncias entre contornos e escores
heurísticos não são notas de proficiência nem probabilidades calibradas.

`praat` usa `Sound.to_pitch_ac` do Parselmouth: autocorrelação convencional,
não a autocorrelação filtrada das versões mais recentes do Praat desktop.
O relatório registra tanto a versão do pacote `praat-parselmouth` quanto a
versão do motor nativo em `software.praat_native`. Uma instalação pode ter
uma versão recente do wrapper e um motor Praat incorporado mais antigo.
Alternar métodos é útil para investigar trajetórias incompletas ou discordantes;
concordância entre dois estimadores não constitui referência verdadeira de F0.

A comparação com `--reference-audio` mede a forma em tempo normalizado,
diferença de registro mediano e razão de duração. Compare a mesma sílaba/tarefa
e condições semelhantes. Uma diferença pequena não garante pronúncia correta.

Formantes, intensidade relativa e VOT manual continuam disponíveis. Praat é
preferido para formantes; o fallback LPC continua exploratório. Intensidade em dBFS ou relativa não é
SPL calibrado. O início automático de voz é um auxílio para VOT, cuja resolução
depende da janela/quadros e exige inspeção manual.

## API Python

```python
from acoustic_lab_gui import AnalysisParams, analyze_audio
from acoustic_lab_gui.audio_io import load_audio
from acoustic_lab_gui.reporting import analysis_report, write_json

audio = load_audio("minha_silaba.wav")
params = AnalysisParams(expected_tone=3, trim_silence=False, analyze_formants=False)
result = analyze_audio(audio.y, audio.sr, params)
print(result.tone_analysis)
write_json("relatorio.json", analysis_report(result, source=audio.path, input_warnings=audio.warnings))
result.timeseries_dataframe().to_csv("quadros.csv", index=False)
```

Os arrays internos usam `NaN` para medições indisponíveis. A exportação JSON
converte esses valores em `null`; o CSV usa campos vazios. O áudio original
não é normalizado por pico automaticamente, para preservar informações de nível
e clipping. Guarde uma cópia dos arquivos originais junto com os relatórios.

## Interface gráfica

```bash
speech-sound-lab gui
# Alternativas existentes:
python -m acoustic_lab_gui
python run_app.py
```

Grave ou carregue áudio, execute Analyze e inspecione o contorno, o diagnóstico
e o resultado tonal. A seleção de região vocálica continua servindo aos
formantes; marcadores de burst/onset servem ao VOT. Este ciclo de melhorias
prioriza processamento e validação, não redesenho visual.

## Avaliação e testes

Prepare um CSV UTF-8 com um arquivo por sílaba:

```csv
path,tone,speaker
gravacoes/ma1_01.wav,1,falante_01
gravacoes/ma2_02.wav,2,falante_02
```

Os caminhos relativos partem da pasta do manifesto. Rótulos aceitos na
avaliação são 1–4; forneça rótulos acústicos adequados à tarefa, revisados por
especialistas. Não misture exemplos de sandhi com rótulos lexicais sem um
protocolo separado.

```bash
speech-sound-lab evaluate corpus.csv --skip-formants --json avaliacao.json
python -m pytest -q
python -m ruff check .
python -m build
```

A avaliação informa matriz de confusão, precisão/recall por tom, resultados por
falante, cobertura, acurácia geral e acurácia apenas nas decisões aceitas.
Um arquivo ilegível aparece como erro no relatório e o comando termina com
código 2. Uma abstenção acústica normal não é falha do processo (código 0).

Há CI configurado para Linux/Windows e Python 3.10, 3.12 e 3.14.
A existência da matriz não significa que todas as combinações foram executadas
localmente; consulte o resultado do workflow correspondente ao commit.

## Referências

pYIN combina candidatos de F0 com rastreamento temporal, como descrito por
[Mauch e Dixon (2014)](https://www.eecs.qmul.ac.uk/~simond/pub/2014/MauchDixon-PYIN-ICASSP2014.pdf).
As decisões de normalização e limiares deste aplicativo são escolhas de
engenharia que ainda precisam de validação independente.

Os efeitos do contexto tonal são discutidos por
[Xu (1994)](https://www.homepages.ucl.ac.uk/~uclyyix/yispapers/tone_perception.pdf);
a variabilidade de T3 e sua relação com T2 é estudada por
[Li et al. (2026)](https://www.homepages.ucl.ac.uk/~uclyyix/yispapers/Li_etAl_SP2026_accepted.pdf).
