# Speech Sound Lab

Aplicativo Python local para análise acústica da fala e estudo dos tons do mandarim.
Praat é o estimador padrão de F0, com pYIN e YIN disponíveis para comparação.
As decisões tonais são hipóteses de forma para sílabas isoladas, com abstenção
explícita; ainda não constituem avaliação validada de pronúncia.

A versão 0.3 inclui um [monitor de F0 em tempo real](speech_sound_lab/docs/LIVE_PITCH.md)
em janela separada, com captura local do microfone e histórico visual contínuo.

O núcleo técnico, a interface existente, a linha de comando e os testes estão em
[`speech_sound_lab/`](speech_sound_lab/README.md).

Consulte a [revisão técnica](speech_sound_lab/docs/TECHNICAL_REVIEW.md) e o
[protocolo de validação](speech_sound_lab/docs/VALIDATION.md) antes de interpretar
as estimativas como uma avaliação de pronúncia.
