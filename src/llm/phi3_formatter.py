"""
Formatação da resposta com a LLM local Phi-3 Mini.

O papel da LLM aqui é SÓ apresentação: ela recebe a pergunta do usuário e as
sinopses recuperadas pela busca semântica e redige uma resposta em linguagem
natural. Ela NÃO faz a recuperação (isso é papel dos índices) — evitando
alucinação de filmes que não estão na base.

Três backends plugáveis (``config.LLM_BACKEND``):

* ``"ollama"``       — chama a API local do Ollama (recomendado; leve, CPU).
                       Pré-requisito: `ollama pull phi3`.
* ``"transformers"`` — carrega ``microsoft/Phi-3-mini-4k-instruct`` via
                       Hugging Face (precisa de mais RAM/VRAM).
* ``"none"``         — não usa LLM; monta a resposta por template. Permite
                       testar todo o pipeline de busca sem baixar modelo algum.

Complexidade da inferência de um Transformer autoregressivo: gerar T tokens de
saída sobre um contexto de P tokens custa ~O((P + T) · T · h) — quadrático no
tamanho da sequência. Por isso o tempo de resposta cresce com o tamanho do
prompt (nº e comprimento das sinopses incluídas).
"""
from __future__ import annotations

from dataclasses import dataclass

import config


@dataclass
class RetrievedDoc:
    """Uma sinopse recuperada, com título e score, para montar o prompt."""
    title: str
    year: str
    genres: list[str]
    summary: str
    score: float


SYSTEM_PROMPT = (
    "You are a helpful movie expert. You answer questions about films using "
    "ONLY the candidate movie summaries provided. If the answer is not in the "
    "candidates, say you are not sure. Be concise and cite the movie title(s)."
)


def build_prompt(question: str, docs: list[RetrievedDoc]) -> str:
    """Monta o prompt de usuário com a pergunta e as sinopses candidatas."""
    lines = [f'Question: "{question}"', "", "Candidate movies:"]
    for i, d in enumerate(docs, 1):
        genres = ", ".join(d.genres[:3]) if d.genres else "n/a"
        # Trunca a sinopse para controlar o tamanho do contexto (custo O(P)).
        summary = d.summary[:600]
        lines.append(
            f"{i}. {d.title} ({d.year}) [{genres}] "
            f"(similarity={d.score:.3f})\n   {summary}"
        )
    lines += [
        "",
        "Using only the candidates above, answer the question. "
        "Recommend or identify the most relevant movie(s) and briefly explain why.",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #
def _format_ollama(prompt: str) -> str:
    import requests

    resp = requests.post(
        f"{config.OLLAMA_HOST}/api/chat",
        json={
            "model": config.OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {
                "temperature": config.LLM_TEMPERATURE,
                "num_predict": config.LLM_MAX_TOKENS,
            },
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


_HF_PIPE = None  # cache do pipeline transformers


def _format_transformers(prompt: str) -> str:
    global _HF_PIPE
    if _HF_PIPE is None:
        import torch
        from transformers import pipeline

        _HF_PIPE = pipeline(
            "text-generation",
            model=config.HF_MODEL,
            torch_dtype=torch.float32,
            device_map="auto",
            trust_remote_code=True,
        )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    out = _HF_PIPE(
        messages,
        max_new_tokens=config.LLM_MAX_TOKENS,
        temperature=config.LLM_TEMPERATURE,
        do_sample=config.LLM_TEMPERATURE > 0,
    )
    return out[0]["generated_text"][-1]["content"].strip()


def _format_template(question: str, docs: list[RetrievedDoc]) -> str:
    """Fallback sem LLM: resposta montada por template (determinística)."""
    if not docs:
        return "Não encontrei filmes correspondentes na base."
    top = docs[0]
    lines = [
        f'Para a pergunta "{question}", o filme mais provável é '
        f"**{top.title}** ({top.year}) — similaridade {top.score:.3f}.",
        "",
        "Outras sugestões relevantes:",
    ]
    for d in docs[1:]:
        lines.append(f"  • {d.title} ({d.year}) — similaridade {d.score:.3f}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Ponto de entrada
# --------------------------------------------------------------------------- #
def format_answer(
    question: str,
    docs: list[RetrievedDoc],
    backend: str | None = None,
) -> str:
    """
    Formata a resposta final usando o backend configurado.

    Faz *fallback* automático para o template se a LLM não estiver disponível,
    para o sistema nunca "quebrar" na demonstração.
    """
    backend = backend or config.LLM_BACKEND

    if backend == "none":
        return _format_template(question, docs)

    prompt = build_prompt(question, docs)
    try:
        if backend == "ollama":
            return _format_ollama(prompt)
        if backend == "transformers":
            return _format_transformers(prompt)
        raise ValueError(f"Backend de LLM desconhecido: {backend}")
    except Exception as exc:  # noqa: BLE001
        # Degrada com elegância: mostra o motivo e usa o template.
        return (
            f"[LLM indisponível ({backend}): {exc}. Usando resposta por template.]\n\n"
            + _format_template(question, docs)
        )
