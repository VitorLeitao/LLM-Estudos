"""Como uma LLM escolhe o próximo token, e por que o KV cache importa."""
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CHECKPOINT = "HuggingFaceTB/SmolLM2-360M"
tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
modelo = AutoModelForCausalLM.from_pretrained(CHECKPOINT).eval()


def probabilidades(logits, temperatura=1.0, top_k=None, top_p=None):
    """Aplica temperatura, top-k e top-p aos logits de um único token."""
    logits = logits / temperatura
    if top_k is not None:
        corte = logits.topk(top_k).values[-1]
        logits = logits.masked_fill(logits < corte, -torch.inf)
    if top_p is not None:
        ordenados, indices = logits.sort(descending=True)
        probs = ordenados.softmax(-1)
        # Remove o token se os anteriores a ele já somam top_p.
        remover = probs.cumsum(-1) - probs >= top_p
        logits = logits.masked_fill(remover.scatter(0, indices, remover), -torch.inf)
    return logits.softmax(-1)


prompt = "The capital of France is"
entradas = tokenizer(prompt, return_tensors="pt")
with torch.no_grad():
    logits = modelo(**entradas).logits[0, -1]  # só a última posição prevê o próximo token

print(f"Prompt: {prompt!r}")
configuracoes = {
    "padrão": {},
    "temperatura 0.5": {"temperatura": 0.5},
    "temperatura 1.5": {"temperatura": 1.5},
    "top_k=3": {"top_k": 3},
    "top_p=0.5": {"top_p": 0.5},
}
for nome, config in configuracoes.items():
    p = probabilidades(logits, **config)
    top = p.topk(3)
    tokens = ", ".join(
        f"{tokenizer.decode([i])!r} {v:.1%}" for v, i in zip(top.values.tolist(), top.indices.tolist())
    )
    print(f"{nome:<16} {int((p > 0).sum()):>6} tokens possíveis | {tokens}")

print("\n=== Estratégias de geração ===")
estrategias = {
    "greedy": {"do_sample": False},
    "amostragem": {"do_sample": True, "temperature": 0.8, "top_p": 0.9},
    "beam search": {"do_sample": False, "num_beams": 5},
}
for nome, config in estrategias.items():
    ids = modelo.generate(**entradas, max_new_tokens=25, **config)
    print(f"{nome}: {tokenizer.decode(ids[0], skip_special_tokens=True)!r}")

print("\n=== KV cache ===")
for usar in (True, False):
    inicio = time.perf_counter()
    modelo.generate(**entradas, min_new_tokens=100, max_new_tokens=100, do_sample=False, use_cache=usar)
    print(f"use_cache={usar!s:<5} {time.perf_counter() - inicio:.1f}s para 100 tokens")
