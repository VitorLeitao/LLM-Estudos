"""Tarefas de texto com pipeline(): pré-processa, passa pelo modelo e pós-processa."""
from transformers import pipeline


def titulo(texto):
    print(f"\n=== {texto} ===")


titulo("Análise de sentimento")
classificador = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
)
frases = ["I finally understood how attention works!", "This error message is useless."]
for frase, r in zip(frases, classificador(frases)):
    print(f"{r['label']:<8} {r['score']:.3f}  {frase}")

titulo("Zero-shot: os rótulos são escolhidos na hora, sem fine-tuning")
zero_shot = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
r = zero_shot(
    "The query is slow because the table has no index.",
    candidate_labels=["databases", "cooking", "politics"],
)
for rotulo, score in zip(r["labels"], r["scores"]):
    print(f"{score:.3f}  {rotulo}")

titulo("Geração de texto")
gerador = pipeline("text-generation", model="HuggingFaceTB/SmolLM2-360M")
saidas = gerador(
    "In this course, we will teach you how to",
    max_new_tokens=20,
    num_return_sequences=2,
    do_sample=True,  # com amostragem, cada execução dá um texto diferente
)
for s in saidas:
    print("-", s["generated_text"])

titulo("Fill-mask")
preenchedor = pipeline("fill-mask", model="google-bert/bert-base-cased")
mascara = preenchedor.tokenizer.mask_token  # muda de modelo para modelo
for r in preenchedor(f"Transformers are used to process {mascara} data.", top_k=3):
    print(f"{r['score']:.3f}  {r['token_str']}")

titulo("NER: pessoas, organizações e lugares")
frase = "My name is Vitor and I studied at UFPE in Recife."
ner = pipeline(
    "ner",
    model="dbmdz/bert-large-cased-finetuned-conll03-english",
    aggregation_strategy="simple",  # junta as sub-palavras de uma mesma entidade
)
for e in ner(frase):
    print(f"{e['entity_group']:<5} {e['score']:.3f}  {e['word']}")

titulo("POS tagging: mesma tarefa (token classification), outros rótulos")
pos = pipeline("token-classification", model="vblagoje/bert-english-uncased-finetuned-pos")
for t in pos(frase):
    print(f"{t['entity']:<6} {t['word']}")
