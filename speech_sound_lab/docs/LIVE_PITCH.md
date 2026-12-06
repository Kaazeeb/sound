# Frequência fundamental em tempo real — versão 0.3

O monitor acompanha a altura da voz em uma janela separada. Mostra F0 em Hz,
nível de entrada em dBFS e os últimos oito segundos do contorno. É útil para
observar subidas, descidas e estabilidade enquanto você pratica uma sílaba.
Não implementa classificação tonal online nem uma nota de pronúncia.

## Usar

1. Abra a interface e clique **Frequência em tempo real…**, na seção de gravação.
2. Escolha o microfone. A seleção inicial acompanha o dispositivo da janela principal.
3. Ajuste a faixa se necessário; o padrão é 60–500 Hz.
4. Clique **Iniciar**, aguarde o estado **Capturando** e fale. **Sem voz** indica ausência de F0 confiável; o gráfico
   mantém lacunas nesses trechos.
5. Clique **Parar** ou feche a janela para encerrar a captura. Aguarde a liberação
   do dispositivo antes de iniciar outra gravação.

Abrir a janela não ativa o microfone. Os controles de dispositivo e faixa ficam
bloqueados durante a captura. A janela principal evita iniciar uma gravação ou
análise de arquivo enquanto o monitor estiver usando ou liberando seus recursos.
Para analisar a sílaba completa e comparar tons, pare o monitor e use a análise
de arquivo/gravação já existente.

Na primeira utilização, as bibliotecas do estimador podem levar alguns segundos
para carregar. A tela continua respondendo e mostra a preparação; a captura só
começa depois que o motor está pronto. É possível cancelar essa preparação.

A instalação precisa do extra `gui`, como a interface principal. Para abrir
apenas o monitor, sem a janela principal:

```bash
speech-sound-lab live
speech-sound-lab live --device 1 --fmin 75 --fmax 650
```

O índice de dispositivo é o mostrado na lista de microfones. Se não houver
entrada disponível, ou o dispositivo estiver ocupado/bloqueado pelo Windows,
a falha aparece no monitor. Troque o dispositivo ou confira o acesso ao
microfone nas configurações do sistema. O processamento permanece local;
este modo não envia áudio e não grava arquivos de som.

## O que a medição representa

F0 é a frequência fundamental estimada da voz, não necessariamente o pico mais
forte de um espectro FFT. O motor usa a autocorrelação convencional do Praat via
Parselmouth, incluindo a decisão nativa de vozeamento e um piso de energia.
A força de autocorrelação não é uma probabilidade de acerto.

O contexto de cálculo padrão é 250 ms, com passo de 10 ms. Quadros só são
publicados após uma margem de contexto futuro de 50 ms, ou maior quando uma
faixa vocal muito grave exige janela maior. A captura usa a taxa suportada
pelo dispositivo; a cópia usada pelo estimador é reamostrada com filtro
antialiasing para no máximo 16 kHz.

**Contexto de 250 ms não significa atraso fixo de 250 ms.** O atraso observado
inclui o buffer do dispositivo, agendamento dos blocos, margem futura, tempo de
cálculo e atualização da interface. O monitor separa tempo de cálculo de atraso
estimado da captura; essa estimativa não é uma medição calibrada do percurso
acústico completo. A taxa de atualização visual é de aproximadamente 20 Hz.

A trajetória online pode diferir da análise de um arquivo completo, pois tem
menos contexto e publica resultados sem revisá-los posteriormente. Ao parar,
os últimos quadros que ainda dependem de contexto futuro não são preenchidos
com áudio artificial. Silêncio, consoantes não vozeadas, crepitação, ruído e
F0 fora da faixa podem produzir lacunas. Ruído periódico e múltiplas vozes
também podem produzir F0 incorreto; a ferramenta não separa falantes.

## Continuidade, recursos e encerramento

A função de captura apenas copia blocos para uma fila limitada. O cálculo roda
em uma thread própria, e somente a thread do Tk atualiza os widgets. Áudio,
resultados pendentes e histórico visual têm limites de tamanho; a sessão não
acumula uma gravação inteira em memória.

Os tempos fornecidos pelo dispositivo preservam a posição dos blocos. Quando
há descarte, overflow ou descontinuidade, o contexto é reiniciado e o contorno
recebe uma lacuna explícita. O sistema não desenha uma ligação artificial
atravessando o áudio perdido. Sob carga, prefere descartar dados atrasados a
exibir uma frequência antiga como se fosse atual. Os contadores aparecem na tela.

Parar limpa imediatamente a leitura atual e inicia a liberação do stream.
Durante **Encerrando**, outro início permanece bloqueado. Fechar a janela ou
o aplicativo também solicita a liberação; nenhum botão de captura inicia
automaticamente uma sessão substituta.

## Verificação

Os testes do projeto incluem áudio sintético com F0 conhecido, variação de
frequência, silêncio/ruído, taxas distintas, fronteiras entre blocos, perdas de
captura, filas limitadas, reinício e encerramento. A integração Tk usa captura
simulada para verificar atualização e limpeza sem gravar o ambiente da máquina
de teste. A CI exercita o núcleo sem GUI e a interface em Windows/Python 3.12.

O desempenho e a latência no microfone real dependem do driver e do computador.
Em um ensaio local de 30 segundos de voz sintética a 44,1 kHz, alimentada em
blocos de 50 ms, o processamento completo por bloco teve mediana de 2,68 ms e
percentil 95 de 3,24 ms após um segundo de aquecimento. O buffer do estimador
permaneceu em até 45.872 bytes. O quadro mais recente estava 55 ms atrás do fim
do áudio fornecido; isso exclui atraso do microfone e do desenho. Esses valores
são observações desse ambiente Windows/Python 3.14, não garantias para qualquer
máquina, e não são um teste acústico do microfone físico.

Consulte também a [validação acústica e tonal](VALIDATION.md) e a
[documentação de streams do sounddevice](https://python-sounddevice.readthedocs.io/en/latest/api/streams.html).
