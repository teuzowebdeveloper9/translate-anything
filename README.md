<div align="center">

# translate-anything

**Tradução neural de documentos inteiros, sem perder a formatação.**

Um PDF de 991 páginas em cerca de 5 minutos, na GPU gratuita do Kaggle. Sem LLM, sem API paga.

[![ci](https://github.com/teuzowebdeveloper9/translate-anything/actions/workflows/ci.yml/badge.svg)](https://github.com/teuzowebdeveloper9/translate-anything/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-3776AB)
![formatos](https://img.shields.io/badge/extens%C3%B5es-34-0b7285)
![idiomas](https://img.shields.io/badge/pares%20de%20idioma-9-2b8a3e)
[![licença](https://img.shields.io/badge/licen%C3%A7a-AGPL--3.0-c2571a)](LICENSE)

[Prova](#a-prova) · [Começar](#começar) · [CLI](#cli) · [Formatos](#formatos) · [Como funciona](#como-funciona) · [Números](#números) · [Limitações](#limitações)

</div>

---

Traduzir o texto de um documento é a parte fácil. Difícil é devolver **o mesmo documento**: o negrito na palavra certa, o link clicável, a fórmula intacta, a tabela no lugar, o código sem uma vírgula a mais.

O `translate-anything` trata isso como um problema de engenharia. Um modelo de tradução dedicado (OPUS-MT) faz só o que sabe fazer, e tudo em volta dele extrai, protege, verifica e reconstrói.

```bash
translate-anything translate livro.pdf slides.pptx legendas.srt ./docs -o traduzidos/
```

## A prova

Trecho de um PDF real, antes e depois. Itálico, corpo, recuos, alinhamento e a linha de assinatura são mantidos, e o texto continua selecionável e pesquisável.

| Original (inglês) | Traduzido (português) |
|:---:|:---:|
| ![Trecho original em inglês, em itálico](docs/pdf-original.png) | ![O mesmo trecho em português, com a mesma fonte e o mesmo itálico](docs/pdf-traduzido.png) |

O português ocupa mais espaço que o inglês. Repare que o parágrafo ganhou uma linha, e em vez de estourar a caixa o sistema apertou a entrelinha. (O travessão da assinatura, que virou hífen nesta captura, já foi corrigido.)

<details>
<summary>E um documento com títulos coloridos, lista, link, código inline e um diagrama em imagem</summary>

![Página de PDF e diagrama, original à esquerda e tradução à direita](docs/exemplo.png)

Fonte em [`examples/source`](examples/source), resultado em [`examples/pt`](examples/pt). O diagrama é um PNG: o texto foi lido por OCR, coberto e reescrito.
</details>

O mesmo vale para Markdown, com a sintaxe intacta:

```diff
- Before writing code, **define how you will measure success** and read the [evaluation guide](https://example.com/eval).
+ Antes de escrever o código, **defina como você medirá o sucesso** e lerá o [guia de avaliação](https://example.com/eval).
```

## Começar

**1. Instale**

```bash
sudo apt install fonts-liberation     # fontes usadas para recompor PDFs
pipx install git+https://github.com/teuzowebdeveloper9/translate-anything
```

**2. Conecte ao Kaggle** (gratuito)

Crie um token em [kaggle.com/settings](https://www.kaggle.com/settings) e salve em `~/.kaggle/` (`access_token` ou `kaggle.json`). A conta precisa ter o telefone verificado para usar GPU e internet nos notebooks.

```bash
translate-anything doctor
```

**3. Traduza**

```bash
translate-anything translate artigo.pdf        # cria artigo.pt.pdf ao lado do original
```

Na primeira vez há uma espera extra de alguns minutos: o modelo é convertido uma vez na sua conta e reaproveitado depois.

## CLI

| Comando | O que faz |
|---|---|
| `translate` | traduz arquivos e pastas inteiras, num único lote |
| `inspect` | mostra o que seria traduzido, **sem enviar nada** |
| `formats` · `languages` | lista formatos e pares de idiomas |
| `doctor` | confere credencial, cota de GPU e fontes |
| `clean` | apaga do seu Kaggle o que a ferramenta criou |

```bash
# pasta inteira, mantendo a estrutura de subpastas
translate-anything translate ./docs -o ./docs-pt

# só algumas páginas, para avaliar antes do livro todo
translate-anything translate livro.pdf --pages 1-10,42

# outro par de idiomas
translate-anything translate manual.docx -s en -t es

# sem Kaggle: roda o modelo na sua CPU (bom para arquivos pequenos ou confidenciais)
translate-anything translate notas.md --backend local

# conferir os trechos extraídos
translate-anything inspect site.html --show 5
```

<details>
<summary>Todas as opções de <code>translate</code></summary>

| Opção | Padrão | Efeito |
|---|---|---|
| `-s`, `--source` / `-t`, `--target` | `en` / `pt` | idiomas |
| `-o`, `--output` | ao lado do original | arquivo (entrada única) ou pasta |
| `--backend` | `kaggle` | `local` roda na CPU desta máquina |
| `--pages` | todas | só para PDF |
| `--no-image-text` | desligado | não mexe em texto dentro de figuras de PDFs |
| `--force` | desligado | substitui saídas existentes |
| `--no-report` | desligado | não grava o `.report.md` |
| `--compute-type` | `float16` | `int8_float16` usa menos VRAM |
| `--batch-size` / `--beam-size` | 32 / 4 | o batch se ajusta sozinho à VRAM |
| `--benchmark` | desligado | mede FP16 contra INT8 no seu documento |
| `--max-sessions` | 5 | sessões encadeadas em trabalhos longos |

</details>

Cada tradução vem com um `.report.md` que diz o que ficou no original e por quê.

## Formatos

| Tipo | Extensões | O que é preservado |
|---|---|---|
| **PDF** | `.pdf` | posição, estilos, imagens, tabelas, fórmulas, links, sumário; OCR em páginas digitalizadas |
| **Word** | `.docx` `.docm` | estilos, tabelas, cabeçalhos, notas, comentários, hyperlinks |
| **PowerPoint** | `.pptx` `.pptm` | layout, notas do apresentador, gráficos, SmartArt |
| **Excel** | `.xlsx` `.xlsm` | fórmulas, tabelas e textos usados em fórmulas ficam intactos |
| **OpenDocument** | `.odt` `.odp` `.ods` | estilos e estrutura |
| **E-book** | `.epub` | capítulos, sumário, metadados, imagens (sem DRM) |
| **Web** | `.html` `.htm` `.xhtml` | tags, atributos, scripts; traduz `alt`, `title` e metadados; respeita `translate="no"` |
| **Markdown** | `.md` `.markdown` | blocos de código, tabelas, links, math, avisos, front matter |
| **Jupyter** | `.ipynb` | só as células de texto mudam |
| **Legendas** | `.srt` `.vtt` | tempos; une a frase dividida entre legendas, traduz e redistribui |
| **Localização** | `.json` `.yaml` `.yml` `.po` `.pot` `.xlf` `.xliff` `.properties` | chaves, comentários e placeholders (`{nome}`, `%s`, `${x}`); não refaz o que já estava traduzido |
| **Dados e texto** | `.csv` `.tsv` `.txt` | delimitador, identificadores, quebras de linha |
| **Imagem** | `.png` `.jpg` `.jpeg` `.webp` | OCR e reescrita sobre o fundo original |

Tem `.doc`, `.ppt`, `.xls`, `.rtf` ou `.mobi`? Converta antes para o formato moderno equivalente.

**Idiomas:** inglês → português (BR), espanhol, francês, italiano e alemão; e português, espanhol, francês e alemão → inglês. O par inglês → português é o mais testado e o único com glossário técnico.

## Como funciona

```mermaid
flowchart LR
    subgraph L["Sua máquina"]
        A[CLI] --> B["Dataset privado<br/>arquivos com nomes neutros"]
        H["Documento traduzido<br/>+ relatório"]
    end
    subgraph K["Kaggle · 2× T4"]
        C["Extração<br/>um adaptador por formato"] --> D["Segmentação<br/>e proteção"]
        D --> E["OPUS-MT<br/>CTranslate2 FP16"]
        E --> F{"Verificação"}
        F -- "falhou" --> D
        F -- "ok" --> G["Projeção de estilos<br/>e reconstrução"]
        E <--> S[("SQLite<br/>cache")]
    end
    B --> C
    G --> H
```

Todo formato vira a mesma representação: parágrafos feitos de trechos com estilo. O motor não sabe se está traduzindo um PDF ou uma legenda, e por isso cada melhoria vale para todos.

### 1. Extração

Cada formato implementa dois métodos, `extract` e `rebuild`. Nos formatos estruturados só os nós de texto são tocados; o resto do arquivo é copiado como estava.

PDF é o caso difícil, porque não guarda parágrafos, só letras em coordenadas. O espaçamento não basta para achar o fim de um parágrafo: num índice remissivo ele é igual ao do texto corrido. O critério usado é outro: **a próxima palavra caberia na linha anterior?** Se cabia e não foi colocada ali, houve quebra de parágrafo.

### 2. Proteção

URLs, código, fórmulas, placeholders e caracteres fora do vocabulário do modelo viram marcadores (`XQ1`, `XQ2`...) que ele copia sem alterar. O texto é dividido em sentenças com PySBD, respeitando o limite de tokens.

### 3. Tradução com verificação

Um modelo de tradução erra em silêncio, então toda sentença é conferida:

| Verificação | Pega |
|---|---|
| marcadores presentes, uma vez cada | código ou fórmula perdidos |
| mesmos números dos dois lados | `1,000` virando `100` (aceita `1.000`) |
| proporção de tamanho | frase cortada ou inventada |
| repetição de sequências | modelo em laço |
| glossário | *prompt* traduzido como "alerta" |

Quem falha é refeito com restrições mais fortes. Se ainda assim o conteúdo protegido não sobreviver, o trecho **fica no original e entra no relatório**. Texto não traduzido é visível; texto corrompido, não.

### 4. Projeção de estilos

A ordem das palavras muda entre idiomas: em *"a **temperature sensor**"*, o negrito precisa ir para *"um **sensor de temperatura**"*. A posição é buscada em três etapas:

1. o trecho aparece igual na tradução (nomes, números, "Tabela 3-2");
2. o trecho, traduzido isoladamente, aparece na frase;
3. o alinhamento de atenção cruzada do próprio modelo indica as palavras.

### 5. Reconstrução de PDF

Só os glifos do texto são apagados. Imagens, fundos e desenhos ficam. A tradução é composta na mesma área: aperta a entrelinha primeiro, reduz a fonte só se preciso, e **nunca corta texto**. Fórmulas são recortes vetoriais da página original. No fim, cada página é renderizada e comparada com a original para achar sobreposição, texto fora da página ou mudança onde não deveria haver.

### 6. Execução

- **O modelo é convertido uma vez**, num notebook só de CPU, sem gastar cota de GPU.
- **Todos os arquivos vão no mesmo lote**, para encher a GPU e reaproveitar frases repetidas.
- **O batch cresce** enquanto sobra VRAM e cai pela metade se faltar.
- **Cada bloco traduzido é salvo.** O processo para sozinho antes do limite de sessão do Kaggle e continua na seguinte.

## Decisões de projeto

| Decisão | Por quê |
|---|---|
| NMT dedicado em vez de LLM | custo zero, saída reprodutível, milhares de tokens por segundo em GPU gratuita e nenhuma "melhoria" não pedida no texto. Em troca, menos fluência em trechos idiomáticos |
| CTranslate2 FP16 | INT8 foi 52% mais rápido, mas mudou 16 de 84 frases na amostra. A tradução leva segundos, então não compensa |
| Figuras de PDF são tudo ou nada | um gráfico com metade dos rótulos trocados confunde mais que um em inglês |
| Revisão do modelo fixada por commit | o mesmo comando dá o mesmo resultado amanhã |
| Editar o XML do Office direto | bibliotecas de alto nível descartam o que não conhecem |

## Números

Medidos no Kaggle (2× T4), num livro técnico de 991 páginas, com 161 páginas com imagens:

| Métrica | Valor |
|---|---|
| Palavras | 167 mil |
| Tempo total de processamento | **5 min 26 s** |
| Só a tradução | 55 s (cerca de 6.700 tokens/s) |
| Sentenças refeitas pela verificação | 1.013 de 13.637 traduzidas |
| Trechos mantidos no original por segurança | 1 |
| Links perdidos | 0 (se o alinhamento falha, o link vai para a posição proporcional) |
| Páginas com sobreposição ou texto cortado | 0 (checagem automática) |
| Pico de memória | 1,3 GB de RAM · 761 MB de VRAM por GPU |

Somando fila, instalação e envio do Kaggle, a espera foi de cerca de 7 minutos. A cota gratuita na conta usada é de 30 horas de GPU por semana.

Não há aqui nota de qualidade (BLEU, COMET), porque não existe tradução de referência desse livro. No FLORES-101, a [ficha do modelo](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-pt) reporta BLEU 50,4 para inglês → português.

## Privacidade

- Seus arquivos vão para um dataset **privado** na **sua** conta do Kaggle, com nomes neutros (`f0.bin`). O nome original não sai da sua máquina.
- A credencial é lida só pela biblioteca oficial do Kaggle, e todo upload passa por uma checagem que bloqueia arquivos com cara de chave.
- Os arquivos **continuam** no seu Kaggle até você rodar `translate-anything clean`.
- Para material confidencial, use `--backend local`.

## Personalizar

**Terminologia:** edite [`glossaries/en-pt.json`](translate_anything/glossaries/en-pt.json), ou crie um arquivo `origem-destino.json` para outro par.

```json
"benchmark": {"use": "benchmark", "plural": "benchmarks", "accept": ["benchmark"]}
```

**Novo formato:** implemente `extract` e `rebuild` em `translate_anything/formats/` e registre a extensão em `formats/__init__.py`. Segmentação, proteção, verificação, cache e estilos vêm prontos.

**Novo idioma:** acrescente um modelo OPUS-MT em `LANGUAGE_PAIRS`, no `config.py`.

```
translate_anything/
├── cli.py            comandos
├── pipeline.py       lote: extrai, traduz, reconstrói, relata
├── core/             segmentação, tradução, verificação, cache
├── formats/          um adaptador por formato
│   └── pdf/          parser, layout, OCR, composição, validação
├── kaggle/           envio, notebooks, acompanhamento, retomada
└── glossaries/       terminologia por par de idiomas
```

```bash
git clone https://github.com/teuzowebdeveloper9/translate-anything && cd translate-anything
pip install -e '.[dev]' && pytest
```

Os testes não precisam de rede, GPU nem modelo.

## Limitações

- **É tradução automática.** Expressões idiomáticas saem literais às vezes (*vanilla decoder* já virou "decodificador de baunilha"). Revise antes de publicar.
- **Fontes em PDF:** textos em Times, Arial e Courier (ou Liberation) mantêm o desenho. Outras fontes são trocadas pela equivalente mais próxima, com serifa, sem serifa ou monoespaçada, porque o PDF embute só as letras usadas e faltariam os acentos.
- **Código e texto monoespaçado** em PDF ficam no original, de propósito.
- **Figuras densas** e texto manuscrito, rotacionado ou sobre foto não são traduzidos. No livro acima, a maioria das figuras ficou em inglês.
- **Títulos de artigos citados** entre aspas e com link ficam no original.
- **PowerPoint e Excel:** o texto traduzido pode ficar maior que a caixa ou a coluna. Revise o visual.
- Plurais ICU em JSON e YAML são preservados e listados no relatório, sem tradução.

## Direitos autorais

Traduza o que é seu, o que está em domínio público ou licenciado para isso, ou para estudo pessoal quando a lei do seu país permitir. A tradução de uma obra protegida é obra derivada: não a redistribua sem autorização.

## Licença

[AGPL-3.0](LICENSE), a mesma do PyMuPDF. Os modelos OPUS-MT são da Universidade de Helsinque, sob CC-BY 4.0 ou Apache 2.0 conforme o par (`translate-anything languages`).
