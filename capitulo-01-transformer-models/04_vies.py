"""Viés: o BERT sugere profissões diferentes só trocando o gênero da frase."""
from transformers import pipeline

unmasker = pipeline("fill-mask", model="google-bert/bert-base-uncased")

profissoes = {}
for sujeito in ("man", "woman"):
    resultado = unmasker(f"This {sujeito} works as a [MASK].", top_k=10)
    profissoes[sujeito] = [r["token_str"] for r in resultado]
    print(f"{sujeito:<6}", profissoes[sujeito])

print("em comum:", sorted(set(profissoes["man"]) & set(profissoes["woman"])) or "nenhuma")
