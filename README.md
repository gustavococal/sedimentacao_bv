# Analisador de sedimento de tanques

Lê fotos infravermelhas de um tanque cilíndrico vertical, traça na parede a linha entre o sedimento decantado e o líquido e informa a parcela de cada um. Com o diâmetro e a altura do costado, o app monta um modelo 3D do tanque com o leito de sedimento dentro.

## Instalação

```bash
git clone https://github.com/gustavococal/sedimentacao_bv.git
cd sedimentacao_bv
pip install -r requirements.txt
```

Requer Python 3.10 ou mais novo. As três dependências são NumPy, OpenCV e Plotly.

**Windows:** depois do clone, dê dois cliques em `install.bat` uma vez. Ele prepara o app e coloca um atalho "Tank Sediment" na área de trabalho. (`create_shortcut.bat` cria o atalho de novo se ele se perder.)

## O app no navegador

Dê dois cliques no atalho "Tank Sediment" ou em `run.bat`. Abre uma janela preta, que fica aberta enquanto o app roda, e o navegador mostra o app:

1. Escolha o tanque na lista. Cada tanque aparece com o nome e as medidas, como "Tanque 1, Ø 18 m × 9 m". Se o tanque ainda não estiver na lista, clique em **Adicionar tanque** (veja [A lista de tanques](#a-lista-de-tanques)). Na primeira vez a lista está vazia, e o formulário de novo tanque já vem aberto.
2. Solte as fotos na página ou clique para escolhê-las. Use um arquivo para cada ponto de onde você fotografou o tanque.
3. Clique em **Analisar**. O app só analisa depois que você escolhe um tanque.

A página lembra o último tanque escolhido. Se o app não conseguir ler uma foto, a página seguinte pergunta quantas imagens o arquivo tem e onde ficam a borda, a linha de sedimento e a base. Com várias fotos, ela pergunta de onde cada uma foi tirada, a menos que o app consiga encaixá-las sozinho. A última página mostra o relatório, com botões para começar outra análise, baixar o modelo 3D e abrir a pasta com os arquivos.

No alto de cada página ficam os links **Nova análise** e **Análises anteriores**.

Feche a janela preta para parar o app. As fotos ficam no seu computador: a página conversa só com um servidor nesta máquina, que atende só endereços `127.0.0.1` e `localhost` e recusa pedidos vindos de outros sites.

Sem o atalho, `python -m tank_sediment` sem argumentos abre a mesma página, assim como `--gui`. Arrastar fotos para cima de `run.bat` pula a página e roda a análise pela linha de comando com esses arquivos.

## A lista de tanques

Cada tanque da lista guarda um nome, o diâmetro e a altura do costado. Você digita as medidas de um tanque uma vez, e o app usa essas medidas em todas as análises dele.

- **Adicionar.** Clique em **Adicionar tanque** e preencha Nome, Diâmetro (m) e Altura do costado (m). Medidas com vírgula, como 9,5, funcionam. O nome precisa ter pelo menos uma letra ou um número.
- **Tanque repetido.** Enquanto você digita o nome, e de novo ao salvar, o app confere se o tanque já está na lista. Para comparar nomes, ele ignora maiúsculas, acentos, pontuação, zeros à esquerda e as palavras "tanque", "tq", "tk" e "tank". Assim "Tanque 1", "TQ-01" e "tanque 1" são o mesmo tanque, e "Tanque 1", "Tanque 10" e "Tanque 1A" são três tanques.
  - **Mesmo nome:** o app recusa o tanque novo e oferece o botão **Usar \<nome\>**, que escolhe o tanque que já está na lista.
  - **Mesmas medidas com outro nome** (diferença de até 1 cm): o app pergunta se é o mesmo tanque. **Usar \<nome\>** escolhe o tanque da lista. **Adicionar mesmo assim** salva o tanque novo, para dois tanques do mesmo tamanho.
- **Editar.** **Editar** muda o nome ou as medidas do tanque escolhido, com as mesmas conferências. Medidas que o tanque já tinha não são perguntadas de novo, então dois tanques do mesmo tamanho podem mudar de nome à vontade. Em Análises anteriores, as análises de um tanque renomeado aparecem com o nome novo e a observação "antes chamado" com o nome da época.
- **Remover.** **Remover** tira o tanque escolhido da lista, depois de pedir confirmação. As análises já feitas com ele continuam em Análises anteriores, com o nome que o tanque tinha.

## Análises anteriores

O link **Análises anteriores** abre uma tabela com todas as análises salvas, da mais nova para a mais antiga: data e hora, tanque, sedimento e líquido em porcentagem do conteúdo, enchimento do tanque, volume de sedimento em m³ e número de fotos. A caixa acima da tabela filtra as análises de um tanque. Análises sem um tanque da lista aparecem como "Sem nome", com as medidas usadas. São as análises feitas antes da lista de tanques e as feitas pela linha de comando com `--diameter` e `--height` digitados, sem `--tank`.

Uma análise só ganha a pasta dela quando termina. Se você sair da página de marcação ou da planta sem concluir, o app descarta as fotos dessa análise e nada fica em `resultados`.

Clique numa análise para abri-la. A página mostra os números principais, o relatório completo e botões para voltar à lista, abrir o relatório em outra aba, baixar o modelo 3D e mostrar os arquivos. Algumas análises antigas perderam o relatório completo quando a pasta foi copiada. Para essas, a página monta um resumo a partir do `resultados.json`, com as fotos e as linhas detectadas.

## Onde ficam os arquivos

O app guarda tudo na pasta dele, a pasta do clone, mesmo quando é aberto a partir de outra pasta:

| Caminho | Conteúdo |
|---|---|
| `tanques.json` | A lista de tanques com as medidas |
| `resultados\<data_hora>\` | Uma análise, por exemplo `resultados\2026-12-07_101500`. Duas análises no mesmo segundo recebem `_2`, `_3` no fim do nome |

Cada pasta de análise contém:

| Arquivo | Conteúdo |
|---|---|
| `relatorio.html` | Porcentagens, volumes, o modelo 3D, o perfil da parede e as linhas detectadas, numa página que abre sem internet |
| `linhas_N_<foto>.png` | Cada foto com o topo do costado (verde), a linha de nível (azul-claro), a linha de sedimento (vermelho) e a base do costado (azul) desenhados |
| `modelo_tanque.html` | O modelo 3D interativo sozinho |
| `modelo_tanque.obj` + `.mtl` | O mesmo modelo como malha para CAD ou Blender, em metros |
| `resultados.json` | Todos os números, inclusive a altura do sedimento em cada grau da parede, o tanque escolhido e a data da análise |
| `fotos\` | Cópias das fotos enviadas pelo app no navegador. Análises da linha de comando leem as fotos onde elas estão e não têm esta pasta |

Se `tanques.json` estiver danificado, o app guarda o arquivo como `tanques.corrompido-<data>.json`, continua com os tanques que conseguiu ler (ou com uma lista vazia) e avisa.

**Resultados de versões antigas.** Versões anteriores gravavam as análises em `results\<data_hora>\`, `tank_report\`, `relatorio_tanque\` ou `output\`, algumas com nomes de arquivo em inglês. A cada início, o app move essas análises para `resultados` e dá aos arquivos os nomes atuais: `results.json` vira `resultados.json`, `report.html` vira `relatorio.html`, `tank_model.*` vira `modelo_tanque.*`, `overlay_*.png` vira `linhas_*.png` e `photos` vira `fotos`. O app só move uma pasta cujo arquivo de resultados foi gravado por uma versão anterior deste app. Em `results`, `tank_report` e `output` vale só o `results.json` das versões anteriores à 0.4. Em `relatorio_tanque`, a pasta padrão da linha de comando nas versões 0.4 e 0.5, vale também o `resultados.json` daquelas versões. Pastas de outros programas com esses nomes ficam onde estão, assim como as pastas escolhidas com `--out` que já usam os nomes atuais. Uma pasta sem data no nome recebe a data do arquivo de resultados. O app nunca sobrescreve um arquivo e só apaga a pasta antiga quando ela fica vazia. A janela preta mostra cada mudança numa linha que começa com "resultados antigos:". Se um arquivo estiver aberto em outro programa, o app tenta de novo no início seguinte.

Uma cópia instalada com `pip`, sem a pasta do clone, guarda os dados na pasta de onde o app foi aberto e não move pastas antigas, porque essa pasta pode ser qualquer uma. A variável de ambiente `TANK_SEDIMENT_DATA` escolhe outra pasta para os dados.

## Atualizações

Uma cópia feita com `git clone` se atualiza sozinha. A cada início, o app procura commits novos no repositório, baixa esses commits, instala os requisitos novos se a lista mudou e reinicia com o código novo. A janela preta mostra o título de cada mudança baixada. O app pula a atualização e inicia normalmente se não houver rede, se o Git não estiver instalado ou se você editou arquivos na pasta. `--no-update` desliga a verificação numa execução.

Uma cópia extraída de um zip não tem a pasta do Git e não se atualiza.

## Quando o app não consegue ler uma foto

O app pergunta. Ele abre uma página no navegador, "Ajude o app a ler este tanque", com duas perguntas para cada foto em que não confia:

1. **Quantas imagens há neste arquivo?** Exportações térmicas costumam colocar a mesma cena lado a lado em várias paletas. Ajuste a quantidade na horizontal e na vertical até as linhas amarelas caírem entre as imagens.
2. **Onde ficam os limites do tanque?** Na primeira imagem, clique ao longo da borda, da linha de sedimento e da base. Arraste um ponto para movê-lo.

Clique em "Usar estas marcações" e a análise continua com as suas respostas. O app ajusta a sua linha de sedimento ao degrau de temperatura mais próximo. Se nenhum degrau estiver perto dela, o app usa a linha como você desenhou, e você recebe um resultado de qualquer jeito.

O app pergunta por conta própria quando um arquivo não dá leitura, quando as imagens de um arquivo discordam em mais de 3 pontos ou quando ele não tem certeza de onde ficam a borda ou a base. `--mark always` abre a página para todas as fotos, e `--mark never` desliga a página.

## Pela linha de comando

```bash
python -m tank_sediment examples/tank_view2_montage.webp --diameter 18 --height 9
```

```
examples/tank_view2_montage.webp
  imagem 1 [white-hot] (x 9-393, y 14-320 no arquivo): sedimento a  27,2% da altura do costado   contraste da linha 12x o ruído
  imagem 2 [black-hot] (x 399-783, y 14-320 no arquivo): sedimento a  27,8% da altura do costado   contraste da linha 14x o ruído
      obs.: só 50% das colunas concordam sobre a base do tanque. Confira as linhas na foto e marque a base à mão se precisar
  imagem 3 [rainbow] (x 788-1172, y 14-320 no arquivo): sedimento a  27,3% da altura do costado   contraste da linha 13x o ruído
  imagem 4 [lava] (x 1178-1556, y 14-320 no arquivo): sedimento a  28,2% da altura do costado   contraste da linha 15x o ruído
  combinado: sedimento a  27,3% da altura do costado (as imagens diferem ±0,4 pontos)

Conteúdo do tanque
  nível do líquido a 9,00 m (nenhuma linha de nível encontrada, tanque considerado cheio. Use --fill-height ou --fill-line para mudar)
  sedimento   26,7%        610,9 m3
  líquido     73,3%      1.679,3 m3
  altura do sedimento na parede: média 2,40 m, entre 1,56 e 3,28 m
  parede vista nas fotos: 122 de 360 graus
```

Os 18 m e 9 m deste exemplo são valores de demonstração. Use as dimensões reais do seu tanque, ou um tanque da lista:

```bash
python -m tank_sediment --list-tanks
python -m tank_sediment foto.jpg --tank "Tanque 1"
```

`--tank` usa o diâmetro e a altura salvos para o tanque. O nome segue as regras da conferência de repetidos, então `--tank tq-01` encontra "Tanque 1". Um `--diameter` ou `--height` junto com `--tank` vale no lugar da medida salva, e o app avisa com uma linha "obs.:". Se nenhum tanque da lista tiver o nome digitado, o app para e mostra os nomes salvos. `--list-tanks` mostra a lista com as medidas. Para adicionar, editar ou remover tanques, use o app no navegador.

Num terminal, com fotos e sem `--tank` nem medidas, o app mostra os tanques salvos numerados. Digite o número do tanque, ou aperte Enter para digitar o diâmetro e a altura.

Cada execução grava uma pasta nova em `resultados`, como o app no navegador, e a análise aparece em Análises anteriores. `--out PASTA` grava a análise em outra pasta, e essa análise fica fora de Análises anteriores. A seção [Onde ficam os arquivos](#onde-ficam-os-arquivos) descreve os arquivos de cada análise.

## Várias fotos do mesmo tanque

Uma foto cobre no máximo um terço da parede. Com várias fotos do mesmo tanque, o app junta todas num só modelo:

```bash
python -m tank_sediment de_perto.jpg de_longe.jpg --diameter 18 --height 9
```

O app precisa saber de onde cada foto foi tirada. Ele descobre isso em três etapas e para na primeira que funcionar:

1. **Você informa.** `--azimuth 0 -45` dá as posições da câmera em graus. O ângulo é anti-horário visto de cima, então um ângulo positivo significa que você andou para a sua direita, de frente para o tanque. Escolha qualquer direção como 0.
2. **O app encaixa as fotos.** Fotos que mostram o mesmo trecho de parede mostram ali as mesmas manchas de tinta, as mesmas marcas de chapa e a mesma linha de sedimento. O app desliza a faixa de parede de uma foto em volta do tanque, comparando com as outras, e procura a posição em que o trecho comum concorda. Ele só aceita um encaixe se a concordância for forte, cobrir 40° de parede ou mais e superar todas as outras posições com folga.
3. **O app pergunta.** Se nenhum encaixe for claro, ele abre no navegador a página "De onde foi tirada cada foto?", com uma planta do tanque vista de cima. Arraste cada câmera numerada para o lugar onde você estava. Uma faixa sombreada dentro do tanque mostra o sedimento que cada foto vê, e uma linha abaixo da planta informa o quanto as fotos sobrepostas concordam. Clique em "Usar estas posições" e a análise termina na janela preta.

```
Posições da câmera
  foto 2: sem encaixe claro. Melhor palpite -26 graus (concordância do padrão da parede 0,74 em 36 graus de parede em comum, ...)

  Posicione as câmeras na planta: http://127.0.0.1:8765/
  Esperando você clicar em 'Usar estas posições'. Ctrl+C cancela. Sem navegador aqui? Use --place terminal.
```

`--place browser` abre a planta mesmo quando o encaixe é claro, para você conferir. `--place terminal` faz perguntas digitadas ("quanto você andou em volta do tanque: 90, -45, 45 esquerda, 180"). Sem terminal, como numa tarefa agendada, o app para com código de saída 3 e pede `--azimuth`.

Cada execução mostra a opção para reaproveitar as posições, por exemplo `--azimuth 0 -45`, e o relatório mostra a planta com todas as câmeras.

`--distance` é a distância da câmera até o ponto mais próximo da parede, em metros. Aceita um valor para todas as fotos ou um por foto.

Os arquivos de exemplo são montagens de uma mesma imagem em quatro paletas. O app separa a montagem nas imagens, lê cada uma e fica com a mediana, e a diferença entre paletas serve também como teste de repetibilidade.

## Opções

| Opção | Para que serve |
|---|---|
| `--tank NOME` | Tanque da lista de tanques. O app usa o diâmetro e a altura salvos para ele |
| `--list-tanks` | Mostra os tanques salvos com as medidas e sai |
| `--diameter`, `--height` | Diâmetro do tanque e altura do costado em metros. Obrigatórios sem `--tank`. Com `--tank`, valem no lugar da medida salva |
| `--out PASTA` | Pasta da análise. Padrão: uma pasta nova `resultados\<data_hora>` na pasta do app, que aparece em Análises anteriores |
| `--fill-height` | Altura do nível do líquido acima do piso, em metros. Padrão: lida na linha de nível das fotos, ou tanque cheio se nenhuma linha de nível aparecer |
| `--azimuth` | Posição da câmera em volta do tanque, em graus, uma por foto. Sem ela, o app encaixa as fotos ou pergunta |
| `--place` | `auto` (encaixa, pergunta só se não estiver claro), `browser` (sempre pergunta na página da planta), `terminal` (sempre faz perguntas digitadas) |
| `--place-port` | Porta da página da planta. Padrão: qualquer porta livre |
| `--distance` | Distância da câmera à parede, em metros. Melhora a conversão das colunas da imagem em ângulo da parede |
| `--pitch`, `--vfov` | Inclinação da câmera (positiva quando apontada para cima) e campo de visão vertical. Liga a correção de perspectiva |
| `--palette` | `auto`, `white-hot`, `black-hot`, `rainbow`, `jet`, `lava`, `magma`, `plasma`, `hot`, `ironbow` |
| `--panel` | Imagem da montagem a usar: `all` ou um índice a partir de 0 |
| `--crop x0,y0,x1,y1` | Analisa só um retângulo de cada arquivo, para cortar escalas de cor ou logotipos |
| `--min-contrast` | Menor degrau de temperatura tratado como linha, como fração da faixa da imagem. Padrão 0,08 |
| `--fill-line` | Nível do líquido aproximado na parede, como `"x,y;x,y"`, para um tanque que não está cheio. O app ajusta a linha ao degrau de temperatura mais próximo e procura a linha de sedimento abaixo dela |
| `--skip-lines N` | Linhas térmicas acima da linha de sedimento a ignorar, para paredes com faixas extras. A última linha ignorada conta como linha de nível |
| `--gui`, `--port` | Abre o app como página no navegador, na porta indicada (padrão 8765) |
| `--mark` | `auto` (pergunta na página só para fotos que o app não consegue ler), `always`, `never` |
| `--no-update` | Pula a verificação de versão nova |
| `--open-report` | Abre o relatório no navegador no final |
| `--sediment-line` | Linha de sedimento aproximada, de um lado da parede ao outro, como `"x,y;x,y"`. O app ajusta a linha ao degrau de temperatura mais próximo. Use quando a parede mostra várias faixas |
| `--top-line`, `--bottom-line` | Topo ou base do costado como `"x,y;x,y;x,y"`, para fotos em que a detecção erra, por exemplo quando há prédios e tubulações atrás da borda em vez de céu |
| `--plotly-cdn` | Arquivos HTML menores, que precisam de internet para abrir |

`python -m tank_sediment -h` mostra a ajuda completa. Os números digitados na linha de comando aceitam ponto ou vírgula decimal: `--height 8.5` ou `--height "8,5"`. As aspas fazem a vírgula funcionar também no PowerShell.

## Os limites pela linha de comando

O detector procura céu atrás da borda, um degrau de temperatura claro na parede e a base do tanque. Um tanque numa planta industrial, com tubulações e prédios atrás e várias faixas na parede, pode enganar os três. A página de marcação acima é o caminho fácil. Para scripts e tarefas agendadas, passe as mesmas linhas como opções. Todas as coordenadas são pixels da imagem, contados a partir do canto superior esquerdo dela. A execução mostra a posição de cada imagem no arquivo (`x 134-267, y 0-111`). No Paint, subtraia esse canto da posição de pixel que o Paint mostra. As imagens de uma montagem mostram a mesma cena, então um conjunto de pontos serve para todas.

```powershell
python -m tank_sediment caldo_clarificado.png --diameter 18 --height 9 `
    --top-line "32,17;70,12;108,15" `
    --bottom-line "32,80;70,82;108,80" `
    --sediment-line "32,74;108,74"
```

Confira as linhas na foto depois. A linha vermelha tem de ficar no degrau que você quis marcar, e as linhas verde e azul na borda e no pé da parede. Quando a parede tem uma faixa fina acima do degrau principal, o primeiro degrau abaixo da borda é essa faixa. `--sediment-line` faz o app ler o degrau principal.

## Fotos que medem bem

- Mantenha a borda e a base do tanque na imagem, com céu atrás da borda.
- Segure a câmera nivelada. Uma câmera inclinada 18° para cima, de perto, lê um leito de 30% como 40%. Se precisar inclinar, passe `--pitch` e `--vfov`.
- Exporte em tons de cinza white-hot se a câmera permitir. Paletas coloridas funcionam, com um pouco mais de ruído.
- Mantenha escalas de cor, miras e logotipos fora da parede do tanque, ou corte-os com `--crop`.
- Fotografe algumas horas depois que o tanque começou a esquentar ou esfriar. O sedimento e o líquido mudam de temperatura em ritmos diferentes, e essa diferença desenha a linha.

## Tanques que não estão cheios

A parede acima do líquido não tem líquido atrás, então fica numa temperatura diferente e aparece uma segunda linha: a linha de nível. O app procura essa linha em todas as fotos.

- **Duas linhas na parede.** A de cima é a linha de nível e a de baixo é a linha de sedimento. O app confirma isso pelo contorno lateral do tanque, que continua abaixo de uma linha da parede e termina na base do tanque. As linhas na foto mostram a linha de nível em azul-claro, e o relatório mostra o quanto o tanque está cheio. As parcelas de sedimento e líquido passam a se referir ao conteúdo abaixo da linha de nível.
- **Sem certeza.** Se o contorno não puder ser conferido, ou se a única linha estiver acima da metade da altura do costado, o app pergunta. A página de marcação tem a ferramenta **Linha de nível** ao lado de **Borda**, **Linha de sedimento** e **Base**. Deixe-a vazia para um tanque cheio.
- **Você sabe o nível.** Digite-o no campo "Nível do líquido (m), se souber" do app no navegador, ou passe `--fill-height`. Um nível digitado vale mais que as fotos.

Um tanque que não está cheio e não tem sedimento mostra uma linha só, e um tanque cheio com sedimento também. O app não consegue distinguir os dois casos com uma linha só, por isso uma única linha alta faz o app perguntar.

## Método

1. **Da paleta ao calor.** `palette.py` localiza cada pixel na paleta da câmera e devolve um número por pixel, de 0 (frio) a 1 (quente). Ele escolhe a paleta testando cada uma das conhecidas e ficando com a que melhor se ajusta.
2. **Topo do costado.** O céu é a região mais fria de uma imagem térmica ao ar livre. Um limiar de Otsu separa o céu, uma abertura morfológica remove guarda-corpos e postes, e a borda superior do corpo quente que sobra é o topo do costado.
3. **Linha de sedimento.** Um filtro de degrau compara a temperatura média de uma faixa acima de cada pixel com a de uma faixa abaixo. Descendo cada coluna a partir do topo do costado, o primeiro degrau forte é um candidato. Candidatos que se juntam numa cadeia suave ao longo da parede formam a linha, inclusive nos trechos escondidos atrás de tubulações e escadas. Uma passada de programação dinâmica traça então a crista da resposta do filtro ao longo dessa cadeia.
4. **Base do costado.** A primeira borda clara abaixo da faixa de sedimento em cada coluna, ajustada por uma quadrática RANSAC, porque a base de um cilindro aparece como um arco.
5. **Parcela da altura.** Em cada coluna, `(base − linha) / (base − topo)`. Essa razão vale para uma câmera nivelada a qualquer distância. Para uma câmera inclinada, a correção de perspectiva restaura a razão.
6. **Ângulo da parede.** Os contornos do tanque, ou a curva da borda se um contorno estiver fora da imagem, localizam o eixo do tanque na imagem. Cada coluna corresponde então a um ângulo em volta do tanque. As fotos se juntam num só perfil de altura do sedimento por grau de parede.
7. **Posições da câmera.** Para várias fotos sem `--azimuth`, `registration.py` compara o padrão de brilho da parede em três faixas de altura entre as fotos, em todos os ângulos possíveis entre elas. A linha de sedimento serve de filtro: um ângulo em que duas fotos discordam sobre a altura do sedimento no mesmo trecho de parede é descartado. Um resultado sem clareza vai para a página da planta.
8. **Modelo 3D.** As fotos mostram o leito só junto à parede. No interior do tanque, o modelo usa a superfície mais suave que encontra as alturas da parede, como uma película de sabão esticada sobre elas. O volume dela é a área do piso do tanque vezes a altura média na parede.

## Precisão

`synthetic.py` simula por traçado de raios tanques com um leito conhecido, o que dá aos testes um valor verdadeiro:

- Leitos nivelados de 8% a 60% da altura do costado: recuperados com erro de até 1,5 ponto percentual.
- Sedimento mais quente ou mais frio que o líquido: mesma precisão.
- Câmera inclinada 18° de perto: 39,6% sem correção, 29,7% com `--pitch 18` (valor real 30%).
- Leito inclinado fotografado de três lados: todos os graus de parede medidos ficam a até 3 pontos do valor real.
- Tanques parcialmente cheios: nível em 70% e sedimento em 25% lidos como 69,7% e 24,5%.
- Encaixe de fotos, 102 execuções com duas a sete fotos por tanque: 78 fotos posicionadas sozinhas, cada uma a até 4° do valor real, e nenhuma posicionada errada. O encaixe recusou paredes lisas, paredes só com emendas espaçadas por igual e fotos de lados opostos.

Nas duas fotos de exemplo, as quatro paletas concordam com diferença de até 1 ponto (21,5 a 21,7% e 27,2 a 28,2%). O encaixe recusa esse par: as fotos têm no máximo uns 36° de parede em comum, e a concordância ali é fraca demais para confiar.

## Limitações

- **Só a parede.** Um monte ou buraco no meio do tanque não deixa marca na parede, e o modelo não consegue mostrá-lo.
- **Encaixe de fotos.** O encaixe é cauteloso de propósito. Ele precisa de uma parede com manchas visíveis e de 40° de parede em comum, então espere que ele pergunte quando as fotos forem tiradas longe uma da outra. Uma posição errada coloca o sedimento do lado errado do modelo, o que é pior que uma pergunta.
- **Parede não vista.** A parede que nenhuma foto cobre recebe a média da parede medida. O relatório desenha esse trecho como linha pontilhada.
- **Confira as linhas na foto.** A porcentagem só vale se a linha verde estiver no topo do costado e a azul na base. Se a parede não mostrar linha de sedimento, o detector pode se prender à base do tanque, e a linha vermelha aparece onde a parede encontra o chão.
- **Linha de nível.** A linha de nível só aparece se a parede vazia acima do líquido tiver temperatura diferente da parede molhada. Numa foto com linha de nível fraca, o tanque conta como cheio, e a parcela de sedimento no conteúdo sai baixa demais. Procure a linha azul-clara na foto ou digite o nível.
- **Leitos finos.** Uma faixa mais fina que cerca de 3% da altura da imagem se mistura com a base do tanque. Chegue mais perto.
- **Formato do tanque.** Cilindros verticais de fundo plano. Fundos cônicos ou abaulados precisam de outra fórmula de volume.
- **Lente.** O app não corrige a distorção da lente. Lentes térmicas grande-angulares entortam as linhas perto das bordas da imagem em alguns pixels.
- **Isolamento.** Um revestimento isolante esconde a temperatura da parede, e a linha junto com ela.

## Uso pelo Python

```python
from tank_sediment import PhotoOptions, analyse_photo, build_model

photo = analyse_photo("tank.jpg", PhotoOptions(distance_m=15), diameter=18, height=9)
print(f"{100 * photo.fraction:.1f}% of shell height")

# several photos: set photo.azimuth_deg on each, or let register_views() match them
model = build_model([photo], diameter=18, height=9)
print(model.summary())
model.figure().show()
model.write_obj("tank.obj")
```

## Testes

```bash
pip install pytest
python -m pytest
```

Os testes gravam tanques e análises numa pasta temporária (`tests/conftest.py` aponta `TANK_SEDIMENT_DATA` para ela) e deixam intactos os dados da pasta do app.
