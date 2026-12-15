# Capítulo 01 - Transformer models

| Script | O que pratica |
|---|---|
| `01_pipelines_texto.py` | `pipeline()`: sentimento, zero-shot, geração, fill-mask, NER e POS |
| `02_qa_resumo_traducao.py` | Perguntas e respostas, resumo e tradução, sem `pipeline()` |
| `03_imagem_e_audio.py` | Classificação de imagem (ViT) e transcrição de áudio (Whisper) |
| `04_vies.py` | Viés de gênero no BERT |
| `05_inferencia.py` | Temperatura, top-k, top-p, beam search e KV cache |

## Diferenças em relação ao curso

O curso foi escrito para versões antigas da biblioteca. No `transformers` 5:

- `pipeline("summarization")`, `pipeline("translation")` e `pipeline("question-answering")` não existem mais.
  O script 02 carrega tokenizer e modelo direto, o que também mostra o que o pipeline fazia por dentro.
- No NER, `grouped_entities=True` virou `aggregation_strategy="simple"`.
- Na geração, uso `max_new_tokens` (só o texto novo) no lugar de `max_length` (prompt + texto novo).

O script 03 usa `openai/whisper-tiny` no lugar do `whisper-large-v3` para rodar em CPU, e precisa do `ffmpeg` instalado.
O script 05 não é do curso: é um complemento à seção teórica de inferência.

## Exercícios do capítulo ("Try it out")

1. **Zero-shot com textos e rótulos próprios:** em `01`.
2. **Gerar 2 textos de ~15 palavras:** em `01` (`num_return_sequences=2`; o limite é em tokens, não em palavras).
3. **Geração em outro idioma:** troque o modelo em `01` por um do [Hub filtrado por português](https://huggingface.co/models?pipeline_tag=text-generation&language=pt).
4. **Palavra de máscara do `bert-base-cased`:** é `[MASK]` (no RoBERTa é `<mask>`). O script lê de `tokenizer.mask_token`.
5. **POS tagging:** em `01`.
6. **Tradução para outros idiomas:** troque o modelo em `02` (`Helsinki-NLP/opus-mt-{origem}-{destino}`).
