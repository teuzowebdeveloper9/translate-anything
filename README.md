# pdf-translator

Traduz PDFs longos (inglês → português do Brasil) preservando layout, imagens, tabelas, fórmulas, código e links.
O computador local orquestra; a tradução neural roda na **GPU do Kaggle**. Não usa LLMs nem APIs de tradução.

```
local: main.py ──► datasets privados (PDF, código, checkpoint) ──► kernel GPU privado ──► PDF + relatório
                                                                       ▲
                            kernel CPU (uma vez): Hugging Face → CTranslate2 FP16
```

## Instalação

```bash
sudo apt install fonts-liberation          # fontes métrica-compatíveis com Times/Arial/Courier
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

O Tesseract só é necessário no Kaggle, onde o notebook o instala.

### Credencial

Usa a que já existe em `~/.kaggle/` (`access_token` ou `kaggle.json`), lida apenas pela biblioteca oficial.
Ela nunca é copiada, e todo upload passa por uma verificação que bloqueia arquivos com cara de credencial.
A conta precisa ter o telefone verificado (GPU e internet nos notebooks).

## Uso

```bash
.venv/bin/python main.py --input livro.pdf --source en --target pt --output livro_traduzido.pdf
```

| Opção | Padrão | Efeito |
|---|---|---|
| `--pages 1-10,42` | tudo | processa só essas páginas (amostra) |
| `--compute-type` | `float16` | `int8_float16` usa menos VRAM |
| `--batch-size` / `--beam-size` | 32 / 4 | o batch se ajusta sozinho à VRAM |
| `--benchmark-int8` | não | compara FP16 e INT8 na amostra |
| `--no-image-text` | não | não toca em textos dentro de figuras |
| `--max-sessions` | 5 | sessões encadeadas para trabalhos longos |

Saídas: o PDF, `*_relatorio.md` e `*_relatorio.json` (tudo que não pôde ser traduzido ou preservado, por página).

## Como funciona

1. **parser** – spans com estilo, sobrescritos, sublinhados e fundos vetoriais, links e fórmulas.
2. **layout** – remonta parágrafos (inclusive cortados pela virada de página) testando se a próxima palavra caberia na linha anterior.
3. **ocr** – Tesseract só em páginas sem texto e em figuras.
4. **segmenter** – sentenças (PySBD) e limite de tokens; fórmulas, URLs e código viram `XQn`, que o modelo copia intacto.
5. **translator** – CTranslate2 em lotes; cada sentença é conferida (placeholders, números, tamanho, repetição, glossário) e refeita se falhar. Itálicos, negritos e links são reposicionados pelo alinhamento de atenção.
6. **checkpoint** – SQLite com cada sentença traduzida; volta para a sessão seguinte.
7. **renderer** – apaga só os glifos e recompõe: primeiro ajusta a entrelinha, depois o corpo. Nunca trunca.
8. **validator** – sobreposição, texto fora da página, imagens perdidas e alterações visuais fora do texto.

## Terminologia

Edite `glossary.json`: `use` é a forma imposta, `accept` as formas toleradas, `_normalize` corrige grafias de Portugal.
Rodar de novo só refaz as sentenças afetadas.

## Retomada

Se cair, rode o mesmo comando. O pipeline também para sozinho antes do limite de sessão do Kaggle, salva o
checkpoint e continua em outra sessão.

## Limitações

- Código e exemplos em fonte monoespaçada ficam no original, de propósito.
- Fórmulas com frações no meio da frase podem dividir a sentença.
- Figuras são tudo-ou-nada: as densas, com OCR incerto ou em que a tradução não cabe ficam no original (listadas no relatório).
- Títulos de artigos citados ficam no original.

## Testes

```bash
.venv/bin/python fonts/fetch.py   # só na primeira vez
.venv/bin/python -m pytest -q
```

## Licenças

Modelo [opus-mt-tc-big-en-pt](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-pt): CC-BY 4.0. PyMuPDF: AGPL-3.0.
O livro traduzido é para uso pessoal: mantenha os datasets privados e não redistribua.
