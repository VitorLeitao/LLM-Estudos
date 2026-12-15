"""Transformers além de texto.

Uso: python 03_imagem_e_audio.py [imagem] [audio]   (caminho local ou URL)
"""
import sys

from transformers import pipeline

BASE = "https://huggingface.co/datasets"
IMAGEM = f"{BASE}/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg"
AUDIO = f"{BASE}/Narsil/asr_dummy/resolve/main/mlk.flac"

imagem = sys.argv[1] if len(sys.argv) > 1 else IMAGEM
audio = sys.argv[2] if len(sys.argv) > 2 else AUDIO

print("=== Classificação de imagem (ViT, encoder) ===")
visao = pipeline("image-classification", model="google/vit-base-patch16-224")
for r in visao(imagem, top_k=3):
    print(f"{r['score']:.3f}  {r['label']}")

print("\n=== Transcrição de áudio (Whisper, encoder-decoder) ===")
transcritor = pipeline("automatic-speech-recognition", model="openai/whisper-tiny")
print(transcritor(audio)["text"])
