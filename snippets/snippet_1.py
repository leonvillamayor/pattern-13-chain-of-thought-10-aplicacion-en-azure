stream = client.chat.completions.create(
    model=deployment,
    messages=[...],
    stream=True,
    logprobs=True,          # booleano: enciende la distribución por token
    top_logprobs=1,         # entero 0–5: devuelve las k alternativas más probables
    ...
)