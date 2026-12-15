"""QA extrativo, resumo e tradução carregando tokenizer e modelo diretamente."""
import torch
from transformers import (
    AutoModelForQuestionAnswering,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)


def responder(pergunta, contexto, checkpoint="distilbert/distilbert-base-cased-distilled-squad"):
    """O modelo não gera texto: aponta onde a resposta começa e termina no contexto."""
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    modelo = AutoModelForQuestionAnswering.from_pretrained(checkpoint)
    entradas = tokenizer(pergunta, contexto, return_tensors="pt", return_offsets_mapping=True)
    offsets = entradas.pop("offset_mapping")[0]
    with torch.no_grad():
        saida = modelo(**entradas)

    # Só vale resposta dentro do contexto (sequência 1), com fim >= início.
    no_contexto = torch.tensor([s == 1 for s in entradas.sequence_ids(0)])
    inicio = saida.start_logits[0].masked_fill(~no_contexto, -torch.inf)
    fim = saida.end_logits[0].masked_fill(~no_contexto, -torch.inf)
    pontos = inicio[:, None] + fim[None, :]
    pontos = pontos.masked_fill(~torch.ones_like(pontos, dtype=torch.bool).triu(), -torch.inf)
    i, f = divmod(pontos.argmax().item(), pontos.shape[1])
    return contexto[offsets[i][0] : offsets[f][1]]


def seq2seq(texto, checkpoint, **geracao):
    """Encoder-decoder: o encoder lê a entrada inteira, o decoder gera a saída."""
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    modelo = AutoModelForSeq2SeqLM.from_pretrained(checkpoint)
    entradas = tokenizer(texto, return_tensors="pt", truncation=True)
    ids = modelo.generate(**entradas, **geracao)
    return tokenizer.decode(ids[0], skip_special_tokens=True)


ARTIGO = """
The Transformer architecture was introduced in 2017 for machine translation. Unlike recurrent
networks, it processes all tokens of a sequence in parallel and relies on attention to decide
which words matter for each position. This made training on huge text collections practical.
Since then, encoder-only models such as BERT became popular for classification, while
decoder-only models such as GPT and Llama became the standard for text generation.
"""

if __name__ == "__main__":
    print("=== Perguntas e respostas (encoder) ===")
    print(responder("When was the Transformer introduced?", ARTIGO.strip()))

    print("\n=== Resumo (encoder-decoder) ===")
    print(seq2seq(ARTIGO.strip(), "sshleifer/distilbart-cnn-12-6", min_length=15, max_length=50))

    print("\n=== Tradução francês -> inglês (encoder-decoder) ===")
    print(seq2seq("J'étudie les modèles de langage.", "Helsinki-NLP/opus-mt-fr-en"))
