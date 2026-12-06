# Revisão técnica — versão 0.2

## Escopo

Revisão da base original `d946249` do repositório `Kaazeeb/sound`, concentrada
na confiabilidade de medições acústicas, interpretação de tons isolados,
reprodutibilidade e execução sem GUI. O aplicativo original já expunha
contorno de F0, intensidade, espectrograma, formantes e VOT manual, mas não
implementava identificação tonal.

## Problemas encontrados e tratamento

| Problema original | Consequência | Tratamento |
|---|---|---|
| YIN com filtro apenas de energia | Ruído/fricativas podiam parecer voz com pitch válido | pYIN padrão e filtros explícitos de periodicidade/energia |
| “Probabilidade” fixa de 0,80 | Aparência de confiança sem evidência | Estimativa real do pYIN ou periodicidade YIN, com semântica declarada |
| `except Exception` em toda extração de pitch | Erros de configuração/backend pareciam ausência de voz | Validação e propagação dos erros |
| Janelas em amostras da taxa original | Comportamento diferente entre 16 e 48 kHz | Análise em taxa controlada e dimensões temporais consistentes |
| Redução de janela para sinais curtos | Poucos períodos para estimar F0 grave | Mínimo de três períodos e abstenção em áudio curto demais |
| Silêncio vazio substituído por áudio artificial | Duração inventada e entrada inválida mascarada | Rejeição explícita de entrada vazia; silêncio real permanece mensurável |
| Conversão de canais antes de escala PCM | Estéreo inteiro perdia escala correta | Conversão PCM antes de mistura, com validação de formato |
| JSON com NaN/Infinity possíveis | Arquivo inválido para leitores JSON estritos | Conversão recursiva para null e serialização estrita |
| VOT assistido aceitava primeiro quadro sem sustentação | Falso início de voz apesar do critério solicitado | Exigência efetiva de quadros consecutivos |
| Quase nenhuma cobertura de testes | Regressões acústicas passavam despercebidas | Casos de F0 conhecido, ruído, silêncio, taxas distintas e entradas inválidas |
| Metadados de pacote sem dependências reais | Instalação incompleta e GUI obrigatória | Pacote instalável com extras e CLI independente |
| Ausência de classificador e avaliação de corpus | Não havia evidência sobre identificação tonal | Classificador conservador e avaliação com erros/abstenções explícitos |

## Arquitetura resultante

1. Carregamento/conversão valida formato, amplitude, número de canais e limites.
2. O sinal original é preservado; a análise remove DC e reamostra apenas a
   cópia usada para pitch com filtro antialiasing.
3. O estimador retorna candidatos/decisões de vozeamento. Critérios adicionais
   retêm apenas quadros com evidência suficiente de periodicidade e energia.
4. F0 em semitons permite descrever forma relativa. Quadros sem suporte continuam
   ausentes, em vez de serem preenchidos com uma frequência.
5. A classificação tonal inspeciona uma sílaba e pode retornar insuficiência,
   ambiguidade ou tarefa sem suporte. Alvo esperado serve ao feedback; não
   altera a inferência.
6. Relatórios carregam parâmetros, versões, diagnósticos e coordenadas de origem.
7. A avaliação compara previsões cegas aos rótulos e contabiliza todas as linhas.

A memória é limitada por duração e também por 12 milhões de amostras de entrada
somadas entre canais. O espectrograma é calculado separadamente em até 24 kHz e
4001 colunas; sua resolução visual não define a resolução da trajetória de F0.
O áudio mono recebido pelo motor ganha um digest SHA-256 canônico com taxa e
contagem de amostras, antes de trim/DC/reamostragem. Assim, gravações ainda não
salvas também têm identificação reproduzível. O hash do arquivo, quando existe,
permanece separado: formatos/cabeçalhos distintos podem conter as mesmas amostras.

A escolha de pYIN é pragmática: o projeto já dependia de librosa, a API oferece
vozeamento e rastreamento temporal e dispensa modelos externos. Ela não
significa superioridade demonstrada a Praat, REAPER, CREPE ou outros métodos em
mandarim. Essa comparação exige um corpus com F0 de referência. O
[manual do Praat](https://www.fon.hum.uva.nl/praat/manual/how_to_choose_a_pitch_analysis_method.html)
recomenda autocorrelação filtrada para intonação; é uma referência útil para
inspeção independente, não um backend de pitch implementado nesta versão.

## Interpretação e limites

O classificador implementa hipóteses sobre formas de contorno isoladas. Seus
limiares e protótipos não foram aprendidos nem calibrados em corpus. Um tom
lexical não é determinado universalmente pela inclinação do F0: registro,
duração, contexto e realização fonética importam. T3 parcial, T2 com curvatura,
tom neutro, sandhi e fala contínua exigem contexto ou modelos específicos.

A ferramenta conserva incerteza em sinais curtos, fragmentados e pouco
periódicos. Isso reduz decisões sem fundamento, mas pode recusar vozes
crepitantes que realizam T3 corretamente. O passo seguinte é medir separadamente
erros de F0, erros de vozeamento e confusão tonal em falantes não usados para
ajustes. Não aumentar a taxa de aceitação simplesmente abaixando limiares.

Clipping, ruído harmônico, reverberação, música, múltiplas vozes e microfone com
processamento agressivo ainda podem produzir medições erradas. Os diagnósticos
não constituem detector completo dessas condições. Preferir gravações próximas,
sem saturação, uma voz e uma sílaba por vez.

A comparação com referência informa distância de forma em semitons, diferença
de F0 mediano e duração relativa. Ela não avalia a consoante, a vogal, a palavra
ou inteligibilidade e não produz nota global de pronúncia.

## Formantes, VOT e manutenção

Formantes são secundários neste escopo. Praat/Parselmouth continua opcional; o
fallback LPC é explicitamente exploratório. Não há validação de F1/F2/F3 em
corpus anotado. VOT automático continua auxiliar, com resolução limitada pela
análise por quadros; a medida final exige inspeção manual.

A versão agora possui empacotamento, interfaces automatizáveis, testes e CI.
Os testes devem acompanhar alterações nos limiares, nas versões de librosa e
no tratamento de áudio. Relatórios incluem versões efetivamente usadas para
que mudanças de dependências não sejam confundidas com evolução do falante.

## Critério de entrega e próximos critérios de qualidade

A versão entrega um núcleo reproduzível e testável, com identificação tonal
limitada e transparente. Para promover a um avaliador validado de pronúncia:
construir corpus consentido e rotulado, definir tarefas/contextos, separar
falantes de desenvolvimento e teste, revisar F0 com especialistas e publicar
métricas com cobertura e incerteza. Consulte [VALIDATION.md](VALIDATION.md).
