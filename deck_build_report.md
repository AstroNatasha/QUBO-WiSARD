# Relatório de build — QUBO-WiSARD.pptx

Data: 2026-07-21. Arquivos gerados: `apresentacao.pptx` (entregável principal) e
`QUBO-WiSARD.pptx` (idêntico, nome antigo) — 24 slides, 13.333×7.5 in, com falas de
roteiro nas notas de todos os 24 slides.

## Ambiente
- **python-pptx não estava instalado** no `.venv`; instalei `python-pptx 1.0.2`
  (puxou lxml 6.1.1, XlsxWriter, typing-extensions). matplotlib 3.11.0,
  numpy 2.5.1, pillow 12.3.0 já presentes. Python 3.14.4.
- API sensível confirmada na 1.0.2: `shape.adjustments[0]`, `add_connector`,
  `prstDash` e `tailEnd` via oxml funcionam sem ajuste.
- soffice + pdftoppm usados para validação (PDF + 24 PNGs, inspecionados um a um).

## Correções nas equações (mathtext não é LaTeX completo)
Tokens que quebravam o render no matplotlib 3.11 (fontset STIX):
- `qubo`: `\Big(`/`\Big)` → `\left(`/`\right)`; removidos os `\!`.
- `sub`: `\dfrac` → `\frac`.
- `schr` e `prob`: `\lvert`/`\rvert` (não suportados) → `|`.

As 12 equações do dict `EQS` foram render-testadas: todas passam.

## Acentuação PT-BR
Restaurada em **todo o texto visível** dos 24 slides e nos rótulos das figuras
(fig_cost, fig_land3d, fig_thermo, fig_pandion): 119 substituições de string
completa, aplicadas com verificação de presença (nenhuma faltou). Ambiente UTF-8;
STIX/DejaVu renderizam os acentos nas figuras corretamente.
(Obs.: sobra um `# quantico` em um comentário de código — não é texto de slide.)

## Defeitos de layout corrigidos (após inspeção dos renders)
- **Slide 4**: rótulo "erro da rede" era cruzado pela curva de descida → subido.
- **Slide 8**: card da equação NP-hard invadia o rodapé "08 Redundância" → subido
  e reduzido para caber acima do rodapé.
- **Slide 12**: legenda "spins acoplados numa rede" colava no rodapé → folga adicionada.
- **Slide 16**: rótulo "quântico: tunela pela barreira" era cruzado pela seta
  vermelha → reposicionado abaixo da linha tracejada, à esquerda.

## Conformidade com a spec (verificada)
- Paleta L preservada; nenhum texto claro sobre fundo claro.
- Equações como PNG transparente (matplotlib mathtext STIX); sem OMML.
- Cambria Math no texto dos slides; diagramas nativos; figuras complexas como imagem.
- 24 slides, sem adicionar/remover/reordenar; nenhum conteúdo novo inventado.
- Slide 19: sem gráfico, qualitativo, âncora "8/9" e a frase exata
  "supera consistentemente a remoção aleatória, em 8 de 9 casos".
- CBCTQ 2026 no singular. Sem em dashes (verificado por grep).

## Ajuste de conteúdo (para atender a restrição da spec)
- **Slide 19**: a segunda bala foi estendida para conter literalmente a frase-âncora
  exigida ("...supera consistentemente a remoção aleatória, **em 8 de 9 casos**").
  Antes, "em 8 de 9 casos" só existia no card "8/9"; agora a frase aparece completa.

## Reframe da narrativa quântica (reframe leve, 24 slides mantidos)
Para o público da Marinha (interessado em embarcado, não em computação quântica),
o quântico foi subordinado de "protagonista" para "opção de futuro sem custo",
plantando a ideia cedo. Quatro linhas de moldura reescritas:
- **Slide 2 (roteiro), item 03**: sub "o que são, e por que se conectam" →
  "clássico hoje, quântico como opção de futuro".
- **Slide 14 (qubit)**: inserido "Não é um requisito: hoje resolvo tudo no clássico."
  logo onde o qubit aparece.
- **Slide 16 (tunelamento)**: legenda passa a fechar com "hoje o annealing clássico
  já resolve isso; o quântico ataca a mesma estrutura de dificuldade, para quando
  amadurecer".
- **Slide 17 (vários hardwares)**: intro explicita "O valor de hoje é clássico e
  roda no hardware de bordo; ... uma opção de futuro sem custo".

Não mexi no kicker "03 · A FÍSICA E O QUÂNTICO" (mantido por ser reframe leve); se
quiser empurrar mais a subordinação, ele é o próximo ponto de maior alavancagem.

## Desvio de ambiente (não afeta o entregável)
- As fontes **Cambria Math** e **STIX** não existem neste sistema. Isso não afeta
  o `.pptx` (o nome da fonte fica gravado no XML e o Google Slides resolve na
  importação) nem as equações (o matplotlib traz o STIX embutido). Só afeta os
  **renders de validação via LibreOffice**, que substituem Cambria Math por uma
  serif genérica — a validação de layout continua válida; o texto real usará
  Cambria Math no Google Slides.
