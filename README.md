# LLM-Estudos

Códigos práticos do meu estudo de LLMs, seguindo o [LLM Course da Hugging Face](https://huggingface.co/learn/llm-course/chapter1/1).
Os resumos teóricos ficam no Notion; aqui fica só a parte prática, uma pasta por capítulo.

| Capítulo | Pasta |
|---|---|
| 01 - Transformer models | [capitulo-01-transformer-models](capitulo-01-transformer-models) |

## Como rodar

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python capitulo-01-transformer-models/01_pipelines_texto.py
```

Na primeira execução os modelos são baixados da Hugging Face e ficam em cache. Tudo roda em CPU.
