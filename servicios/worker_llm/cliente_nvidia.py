import os
from openai import OpenAI

def generar_resumen(decision: str, razones: list[str]) -> str:
    """Genera una explicación breve de una decisión de fraude."""

    cliente = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=os.environ["NVIDIA_API_KEY"],
        timeout=30.0,
        max_retries=0
    )

    respuesta = cliente.chat.completions.create(
        model=os.environ["NVIDIA_MODEL"],
        messages=[
            {
                "role": "system",
                "content": (
                    "Eres un asistente para analistas de fraude. "
                    "Explica en una o dos frases por qué se tomó la decisión. "
                    "Relaciona la decisión con las señales proporcionadas. "
                    "No te limites a repetir o enumerar las razones. "
                    "No inventes información ni afirmes que un fraude "
                    "está confirmado si no existe evidencia suficiente. "
                    "Responde siempre en español."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Decisión: {decision}. "
                    f"Razones: {'; '.join(razones)}"
                )
            }
        ],
        temperature=0.2,
        max_tokens=256,
        extra_body={
            "chat_template_kwargs": {
                "enable_thinking": False
            }
        } if os.environ["NVIDIA_MODEL"] == "nvidia/nemotron-3.5-lightning-30b-a3b" else None
    )

    texto = respuesta.choices[0].message.content

    if not texto:
        raise ValueError("NVIDIA no devolvió una explicación.")

    return texto.strip()