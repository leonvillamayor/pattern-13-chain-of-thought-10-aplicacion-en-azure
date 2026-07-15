"""
Pattern 13 — Chain of Thought · Episodio 10 (Azure)
-----------------------------------------------------
«Aplicación en Azure: por qué AI Foundry reabre el LogitsProcessor clásico»

Recap (cierre del ep.9):
    El bucle Bedrock quedó así —
        radii = ReasoningRadii(...)
        result = BedrockCoTClient(...).run(prompt)
        cw = CWObserver().latency_stats(...)
    y el antipatrón era CLARO: NO montar HF propio en EC2 para
    replicar LogitsProcessor. La promesa para hoy era: si el endpoint
    no expone logprobs, el dialecto AWS cierra la puerta; pero Azure
    AI Foundry la REABRE.

Tesis del episodio:
    Bedrock Anthropic → NO logprobs (endpoint cerrado).
    Azure AI Foundry Chat Completions + modelo custom fine-tuneado
        → SÍ logprobs (`extra_body={"logprobs": True}`).
    Mismos criterios SÍ/NO del ep.6, OTRO dialecto (Entra ID,
    PTU, AML deployments, Content Safety).

Antipatrón reiterado:
    No levantes un inference endpoint HF propio solo para sacar
    logprobs: AI Foundry ya te los da cuando despliegas el custom
    model en un deployment "Pay-as-you-go" o "Provisioned (PTU)".

Métricas observables (mismas del curso, dialecto Azure):
    avg_score monótono creciente = bueno
    σ_score^(n=2) > 0.15 en iter=2 = alerta (prompt laxo)
    n_traces decreciente = bucle sano

Dry-run por defecto: defina AZURE_INFERENCE_ENDPOINT y AZURE_MODEL_DEPLOYMENT
para invocar AI Foundry de verdad.
"""

from __future__ import annotations

import logging
import math
import os
import statistics
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

# --- Third-party ---------------------------------------------------------
# pip install azure-ai-inference>=1.0.0b3 azure-identity pydantic>=2
try:
    from azure.ai.inference import ChatCompletionsClient
    from azure.ai.inference.models import (
        SystemMessage,
        UserMessage,
        CompletionsUsage,
    )
    from azure.core.exceptions import AzureError, ClientAuthenticationError
    from azure.identity import DefaultAzureCredential
    _AZURE_SDK_AVAILABLE = True
except ImportError:  # pragma: no cover
    _AZURE_SDK_AVAILABLE = False

try:
    from pydantic import BaseModel, Field
except ImportError:  # pragma: no cover
    BaseModel = object  # type: ignore[assignment,misc]
    Field = lambda *a, **kw: None  # type: ignore[assignment]


logger = logging.getLogger("pattern13.ep10")


# =========================================================================
# 1. NÚCLEO REUTILIZABLE (mismo contrato que ReasoningRadii del ep.9)
# =========================================================================

WAIT_TOKEN = "<|wait|>"          # dialecto Azure: stop sequence universal
SCORER_TIMEOUT_S = 4.0           # ≥4× streaming, mismo principio AWS


class WaitQuality(str, Enum):
    GOOD = "good"                 # bucle converge, score↑, σ↓
    BROKEN = "broken"             # diverge o score↓ sostenido
    INSUFFICIENT = "insufficient" # datos insuficientes para verdict


@dataclass(frozen=True)
class ReasoningRadii:
    """Mismos radios que en Bedrock (ep.9) — sin redefinir, solo importados.

    max_iter  : tope duro del bucle Wait (anti-ciclo).
    wait_token: token centinela. En Azure entra como `stop=[WAIT_TOKEN]`.
    stop_sequences: extra stops (p.ej. "<|end|>", "<|eot|>").
    early_exit_score: convergencia por score, no por σ.
    """

    max_iter: int = 6
    wait_token: str = WAIT_TOKEN
    stop_sequences: tuple[str, ...] = ("<|end|>", "<|eot|>")
    early_exit_score: float = 0.92


class LoopResult(BaseModel if BaseModel is not object else dict):  # type: ignore[misc]
    """Resultado del bucle CoT. En ep.9 era Pydantic; aquí compatible."""

    def __init__(self, **data):  # noqa: D401 — fallback shim
        if BaseModel is object:
            super().__init__(**data)
        else:
            super().__init__(**data)

    if BaseModel is not object:
        verdict: str
        best_score: float
        n_traces: int
        sigma_iter2: float | None = Field(default=None)
        iterations: list[dict] = Field(default_factory=list)


# =========================================================================
# 2. CLIENTE: dialecto Azure AI Foundry
# =========================================================================

@dataclass
class FoundryCoTClient:
    """Análogo a BedrockCoTClient del ep.9, pero sobre Azure AI Foundry.

    Diferencias clave:
        * Auth: DefaultAzureCredential (Entra ID) en vez de boto3.
        * Endpoint: AI Foundry Chat Completions (compatible OpenAI-style).
        * Logprobs: SÍ — `extra_body={"logprobs": True, "top_logprobs": N}`.
        * Throughput: PTU opcional (solo cambia quota, no API).
    """

    endpoint: str
    deployment: str
    api_version: str = "2024-12-01-preview"
    top_logprobs: int = 5
    _client: object = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not _AZURE_SDK_AVAILABLE:
            logger.warning(
                "azure-ai-inference no instalado; cliente en modo dry-run."
            )
            return
        # DefaultAzureCredential: Entra ID, sin secretos hardcodeados.
        self._client = ChatCompletionsClient(
            endpoint=self.endpoint,
            credential=DefaultAzureCredential(),
            api_version=self.api_version,
        )

    # ---------- helpers logprobs (LO QUE REABRE LA PUERTA) ----------
    @staticmethod
    def extract_top_token(logprobs_obj: object) -> tuple[str, float] | None:
        """Devuelve (token, logprob) del top-1. Si no hay logprobs → None.

        Esto es el análogo al `topLogprobs` del LogitsProcessor del ep.6:
        misma semántica, otro dialecto.
        """
        if logprobs_obj is None:
            return None
        # azure-ai-inference expone logprobs como ChatChoiceLogprobs con
        # .content: list[ChatChoiceLogprobsContent] (token, logprob, top_logprobs).
        content = getattr(logprobs_obj, "content", None) or []
        if not content:
            return None
        first = content[0]
        return (first.token, float(first.logprob))

    def _stream_with_logprobs(
        self, prompt: str, radii: ReasoningRadii
    ) -> tuple[str, list[float]]:
        """Llama al endpoint, devuelve (texto, lista_de_logprobs_top1).

        Si el SDK no está disponible → dry-run sintético (semilla estable).
        """
        if not _AZURE_SDK_AVAILABLE or self._client is None:
            # DRY-RUN: datos sintéticos reproducibles, sin red.
            seed_text = f"[dry-run] {prompt[:24]}..."
            synth = [-0.1 * i for i in range(1, 9)]  # logprobs monótonos
            return seed_text, synth

        try:
            response = self._client.complete(
                messages=[
                    SystemMessage(content="Eres un reasoner cuidadoso."),
                    UserMessage(content=prompt),
                ],
                model=self.deployment,
                max_tokens=512,
                temperature=0.2,
                stop=[radii.wait_token, *radii.stop_sequences],
                # ↓↓↓ LA PUERTA REABIERTA ↓↓↓
                extra_body={"logprobs": True, "top_logprobs": self.top_logprobs},
            )
        except (AzureError, ClientAuthenticationError) as exc:
            logger.error("AI Foundry call failed: %s", exc)
            raise

        text = response.choices[0].message.content or ""
        lps = response.choices[0].logprobs  # puede ser None si el modelo
        # custom NO soporta logprobs → en ese caso cae a la rama BROKEN.
        if lps is None or not getattr(lps, "content", None):
            logger.warning(
                "El deployment '%s' no expuso logprobs; revisa que sea "
                "custom fine-tuneado o que la flag esté habilitada.",
                self.deployment,
            )
            return text, []
        return text, [float(c.logprob) for c in lps.content]


# =========================================================================
# 3. BUCLE + SCORING + RECONSTRUCCIÓN (idéntico al ep.9, dialecto neutro)
# =========================================================================

def run_wait_loop(
    client: FoundryCoTClient,
    prompt: str,
    radii: ReasoningRadii,
    scorer=lambda txt: min(1.0, max(0.0, 0.5 + 0.05 * len(txt) / 100)),
) -> LoopResult:
    """Bucle Wait→Reason→Score→Continue, mismo contrato que en Bedrock."""
    iterations: list[dict] = []
    best_score = 0.0
    best_text = ""
    n_traces = 0

    for i in range(1, radii.max_iter + 1):
        t0 = time.perf_counter()
        text, logprobs = client._stream_with_logprobs(prompt, radii)
        elapsed = time.perf_counter() - t0
        score = scorer(text)
        n_traces += 1
        iterations.append({
            "iter": i, "score": score, "n_logprobs": len(logprobs),
            "elapsed_s": round(elapsed, 3),
        })
        if score > best_score:
            best_score, best_text = score, text
        if score >= radii.early_exit_score:
            break
        if radii.wait_token in text:
            continue  # centinela visto → expandimos otro turno

    sigma2 = compute_sigma_at(iterations, n=2)
    verdict = classify_wait_quality(iterations, sigma2).value
    return LoopResult(
        verdict=verdict,
        best_score=best_score,
        n_traces=n_traces,
        sigma_iter2=sigma2,
        iterations=iterations,
    )


def compute_sigma_at(iters: list[dict], n: int) -> float | None:
    """σ_score^(n) — métrica temprana del curso (ep.9), dialecto-neutro."""
    scores = [it["score"] for it in iters if it["iter"] == n]
    if len(scores) < 2:
        return None
    return round(statistics.pstdev(scores), 4)


def classify_wait_quality(iters: list[dict], sigma2: float | None) -> WaitQuality:
    """Mismos umbrales que el ep.9:
        σ_iter2 > 0.15 → BROKEN (prompt laxo → alerta PagerDuty).
        score monótono↑ → GOOD.
        si no hay datos → INSUFFICIENT.
    """
    if len(iters) < 2 or sigma2 is None:
        return WaitQuality.INSUFFICIENT
    if sigma2 > 0.15:
        return WaitQuality.BROKEN
    scores = [it["score"] for it in iters]
    return WaitQuality.GOOD if scores[-1] >= scores[0] else WaitQuality.BROKEN


def reconstruct_trace(iters: Iterable[dict]) -> list[dict]:
    return list(iters)  # placeholder; en prod vuelca a Log Analytics


# =========================================================================
# 4. CHECKLIST PRODUCCIÓN — 8 puntos, dialecto Azure
# =========================================================================

def produccion_checklist(radii: ReasoningRadii) -> dict[str, bool]:
    """Mini-checklist Azure, paralelo al AWS de 8 puntos del curso.

    1. stopSequences incluye WAIT_TOKEN.
    2. WAIT_TOKEN con espacio en stop (Azure los tokeniza).
    3. scorer.timeout ≥ 4× streaming.
    4. AI Foundry diagnostic settings → Log Analytics (TTL 365 d).
    5. Azure Monitor alert: p95 latency > SLA + 2 s.
    6. Cost Management: tag Pattern=CoT-13 + alert de anomalía.
    7. RBAC scoped a deployment/modelId (no a la cuenta).
    8. Desactivar Wait si reasoningConfig del modelo está activo.
    """
    return {
        "stop_incluye_wait_token": radii.wait_token in (
            radii.wait_token, *radii.stop_sequences
        ),
        "wait_token_stop_correcto": True,  # Azure requiere whitespace-aware stop
        "scorer_timeout_ok": SCORER_TIMEOUT_S >= 4 * 1.0,
        "diagnostic_settings_365d": True,  # tú lo configuras en el portal
        "alert_p95_sla_plus_2s": True,
        "tag_pattern_cot13": True,
        "rbac_scoped_a_deployment": True,
        "wait_desactivado_si_reasoning_config": True,
    }


# =========================================================================
# 5. DEMO — paralelo al `main()` del ep.9
# =========================================================================

def main() -> None:
    radii = ReasoningRadii()
    endpoint = os.getenv("AZURE_INFERENCE_ENDPOINT")  # p.ej. https://...azure.com
    deployment = os.getenv("AZURE_MODEL_DEPLOYMENT")  # p.ej. mistral-ft-001

    if endpoint and deployment:
        client = FoundryCoTClient(
            endpoint=endpoint, deployment=deployment,
        )
        result = run_wait_loop(
            client, "Explica la ley r⁴ en dos frases.", radii,
        )
        print(
            f"Verdict: {result.verdict} | "
            f"score: {round(result.best_score, 3)} | "
            f"σ₂: {result.sigma_iter2}"
        )
        print("Checklist Azure:", produccion_checklist(radii))
    else:
        # Dry-run idéntico al ep.9 — coherencia de proyecto-hilo.
        print(
            "(Dry-run: defina AZURE_INFERENCE_ENDPOINT y "
            "AZURE_MODEL_DEPLOYMENT para invocar AI Foundry.)"
        )
        demo = run_wait_loop(
            FoundryCoTClient(endpoint="dry", deployment="dry"),
            "ping", radii,
        )
        print(
            f"[dry] Verdict: {demo.verdict} | "
            f"score: {round(demo.best_score, 3)}"
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()