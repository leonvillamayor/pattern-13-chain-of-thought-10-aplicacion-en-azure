"""
Pattern 13 — Chain of Thought · Episodio 10 (Azure AI Foundry).
Mapeo AWS→Azure pieza a pieza, mismo orden que el ep.9.
Recap: en Bedrock cerramos con `radii=radii`, `result["verdict"]`, `CWObserver`
y `produccion_checklist`. Aquí solo cambia el dialecto: el LogitsProcessor
clásico del ep.6 VUELVE porque AI Foundry + modelos custom fine-tuneados
SÍ exponen `logprobs` en Chat Completions.

Operativa del episodio:
    dialecto cambia, LogitsProcessor no.

Dependencias (ep.10):
    pip install azure-ai-inference azure-identity azure-monitor-ingestion
                    azure-monitor-query openai python-dotenv

Env / Entra ID (sin secrets en disco):
    AZURE_AI_PROJECT_ENDPOINT="https://<account>.services.ai.azure.com/api/projects/<proj>"
    AZURE_AI_MODEL_DEPLOYMENT="ft-cot-wait-13"          # fine-tune con logprobs
    AZURE_DC_ENDPOINT="https://dc-<region>.logs.azure.com"   # Data Collection Endpoi
    AZURE_DC_RULE_ID="dcr-xxxxxxxxxxxxxxxx"             # Data Collection Rule
    AZURE_DC_STREAM="Custom-CoT13_AzureWait"
    AZURE_LOG_PROBS=True                                 # flag central del ep.10
"""

from __future__ import annotations

import os
import json
import math
import time
import statistics
import logging
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable

from azure.identity import DefaultAzureCredential
from azure.ai.inference import ChatCompletionsClient
from azure.ai.inference.models import (
    SystemMessage,
    UserMessage,
    AssistantMessage,
    ToolMessage,
)
from azure.core.exceptions import ClientError
from azure.monitor.ingestion import LogsIngestionClient
from azure.monitor.query import LogsQueryClient

# ---------------------------------------------------------------------------
# Configuración — espejo Azure de `BedrockWaitConfig` (ep.9)
# ---------------------------------------------------------------------------

WAIT_TOKEN = "wait"  # mismo token, distinto dialecto


@dataclass(frozen=True)
class AzureWaitConfig:
    """Equivalente Azure de `BedrockWaitConfig`. stop_sequences vive en el
    parámetro `stop` de Chat Completions; WAIT_TOKEN se guarda ahora en
    App Configuration / Key Vault (no SSM)."""

    endpoint: str
    model_deployment: str
    max_iter: int = 4
    timeout_s: float = 30.0
    stop_sequences: tuple[str, ...] = (f" {WAIT_TOKEN}",)  # ⚠ con ESPACIO previo
    temperature: float = 0.2
    logprobs: bool = True
    top_logprobs: int = 4                 # FT custom acepta 1..5
    request_timeout_s: float = 120.0      # scoring timeout ≥ 4× streaming


def _load_cfg() -> AzureWaitConfig:
    ep = os.environ["AZURE_AI_PROJECT_ENDPOINT"]
    dep = os.environ["AZURE_AI_MODEL_DEPLOYMENT"]
    return AzureWaitConfig(
        endpoint=ep,
        model_deployment=dep,
        logprobs=os.getenv("AZURE_LOG_PROBS", "true").lower() == "true",
    )


# ---------------------------------------------------------------------------
# Recurso Azure — equivalente a `ChainOfThoughtRunner` (ep.9) y al cliente
# Bedrock de `BedrockCoTClient`. Auth vía Entra ID, sin keys.
# ---------------------------------------------------------------------------

class AzureCoTClient:
    """Wrapper de `ChatCompletionsClient` con reuso de conexión y extracción
    del header `x-ms-request-id` (≠ `x-amzn-requestid` de AWS)."""

    def __init__(self, cfg: AzureWaitConfig) -> None:
        self.cfg = cfg
        # DefaultAzureCredential: az login / managed identity / env / workload.
        # Sustituye a las AWS_ACCESS_KEY_ID del ep.9.
        self._cred = DefaultAzureCredential()
        self._client = ChatCompletionsClient(
            endpoint=cfg.endpoint,
            credential=self._cred,
            model=cfg.model_deployment,
        )

    # ---- streaming con timeout y captura de request-id -----------------

    def stream_turn(
        self,
        messages: list,
        request_id_holder: dict[str, str],
    ) -> tuple[str, dict[str, Any]]:
        """Una iteración. Devuelve (texto, meta) donde meta lleva
        request_id y, si logprobs=True, la lista de tokens top-logprobs."""
        # El timeout por turno es ≥ 4× streaming para no abortar el scorer.
        kwargs: dict[str, Any] = {
            "messages": messages,
            "temperature": self.cfg.temperature,
            "max_tokens": 512,
            "stop": list(self.cfg.stop_sequences),
        }
        if self.cfg.logprobs:
            # AI Foundry soporta `logprobs` top-level para FT-OAI-compatible;
            # algunos enrutadores lo exigen bajo `extra_body`.
            try:
                resp = self._client.complete(
                    **kwargs,
                    logprobs=True,
                    top_logprobs=self.cfg.top_logprobs,
                    stream=False,
                )
            except (TypeError, ClientError):
                resp = self._client.complete(
                    **kwargs,
                    extra_body={"logprobs": True,
                                "top_logprobs": self.cfg.top_logprobs},
                    stream=False,
                )
            meta: dict[str, Any] = {
                "request_id": getattr(resp, "id", None),    # chatcmpl-…
                "logprobs": getattr(resp.choices[0], "logprobs", None),
                "x_ms_request_id": getattr(resp, "x_ms_request_id", None),
            }
            text = resp.choices[0].message.content or ""
            request_id_holder["id"] = meta["x_ms_request_id"] or meta["request_id"] or ""
            return text, meta
        # ---- fallback sin logprobs (modelo no-FT / reasoning_effort) -----
        resp = self._client.complete(**kwargs, stream=False)
        text = resp.choices[0].message.content or ""
        request_id_holder["id"] = getattr(resp, "id", "")
        return text, {"request_id": request_id_holder["id"], "logprobs": None}


# ---------------------------------------------------------------------------
# LogitsProcessor clásico del ep.6 — REABIERTO. La regla: si top_logprobs
# contiene WAIT_TOKEN con prob alta durante k iteraciones, rompe el bucle.
# ---------------------------------------------------------------------------

WAIT_LOGP_THRESHOLD = -1.5   # ln(p) por encima de este → token plausible


@dataclass
class LogitsWaitGate:
    """Lectura del `logprobs.content[i].top_logprobs` estilo OpenAI.
    Devuelve (entrega?, motivo)."""

    iter_index: int
    decided_break: bool = False
    reason: str = ""

    def evaluate(self, logprobs_obj: Any, tokens_out: list[str]) -> None:
        if not logprobs_obj or not getattr(logprobs_obj, "content", None):
            self.reason = "no_logprobs"
            self.decided_break = False
            return
        votes = 0
        for tok_holder in logprobs_obj.content:
            tl = getattr(tok_holder, "top_logprobs", None) or []
            for c in tl:
                tok = (getattr(c, "token", "") or "").strip().lower()
                lp = float(getattr(c, "logprob", -99.0))
                if tok == WAIT_TOKEN and lp > WAIT_LOGP_THRESHOLD:
                    votes += 1
        # criterio: en ≥ 2 iteraciones el token es plausible → decide break.
        if self.iter_index >= 2 and votes >= 2:
            self.decided_break = True
            self.reason = f"wait_token_logprob_plausible_votes={votes}"
        else:
            self.decided_break = False
            self.reason = f"votes={votes}"


# ---------------------------------------------------------------------------
# Stream monitor — espejo de `StreamMonitor` (ep.9), con reset() entre turnos.
# ---------------------------------------------------------------------------

class AzureStreamMonitor:
    """Latencias, tokens y residuo cross-turn. reset() entre iteraciones."""

    def __init__(self) -> None:
        self.t0: float = 0.0
        self.tokens_out: list[str] = []
        self.samples: list[float] = []

    def start(self) -> None:
        self.t0 = time.perf_counter()

    def lap(self, n_tokens: int) -> None:
        self.samples.append(time.perf_counter() - self.t0)
        self.tokens_out.extend(["tok"] * n_tokens)

    def reset(self) -> None:
        self.t0 = 0.0
        self.samples.clear()
        self.tokens_out.clear()

    @property
    def p95(self) -> float:
        return statistics.quantiles(self.samples, n=20)[18] if len(self.samples) >= 5 else 0.0


# ---------------------------------------------------------------------------
# Resultado del bucle — mismo dataclass que `LoopResult` del ep.9.
# ---------------------------------------------------------------------------

@dataclass
class LoopResult:
    verdict: str               # "good" | "broken" | "insufficient"
    best_score: float
    iters: int
    request_id: str = ""
    trace: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Bucle microscópico — suficiente/defendible SIN nodo completo
# (pendiente del ep.9, cerrado aquí).
# ---------------------------------------------------------------------------

def run_wait_loop(client: AzureCoTClient,
                  cfg: AzureWaitConfig,
                  prompt: str) -> LoopResult:
    """Versión microscópica: mono-diálogo, scorer por logprob-mass de la
    respuesta final. Suficiente para defender el patrón sin desplegar un
    nodo de scoring separado."""

    monitor = AzureStreamMonitor()
    req_id_holder: dict[str, str] = {}
    history: list = [SystemMessage("Eres riguroso. Indica 'wait' "
                                   "si necesitas verificar."),
                     UserMessage(prompt)]
    best_score, best_text, best_iter = 0.0, "", 0
    gate = LogitsWaitGate(iter_index=0)

    for i in range(1, cfg.max_iter + 1):
        gate.iter_index = i
        monitor.reset()
        monitor.start()
        text, meta = client.stream_turn(history, req_id_holder)
        monitor.lap(len(text.split()))

        # ---- scoring microscópico vía logprob-mass si hay logprobs ----
        if meta.get("logprobs"):
            ll = [float(c.logprob)
                  for th in meta["logprobs"].content
                  for c in (getattr(th, "top_logprobs", None) or [])
                  if (getattr(c, "token", "") or "").strip()]
            score = math.exp(sum(ll) / max(len(ll), 1)) if ll else 0.0
        else:
            score = 0.5 + 0.5 * (1 - i / cfg.max_iter)   # proxy cuando no FT

        if score > best_score:
            best_score, best_text, best_iter = score, text, i

        history.append(AssistantMessage(text))
        gate.evaluate(meta.get("logprobs"), monitor.tokens_out)
        if gate.decided_break:
            break

    verdict = ("broken" if best_score < 0.3 else
               "insufficient" if best_score < 0.6 else "good")
    return LoopResult(
        verdict=verdict,
        best_score=best_score,
        iters=best_iter,
        request_id=req_id_holder.get("id", ""),
        trace=[{"iter": best_iter, "score": best_score, "text": best_text}],
    )


# ---------------------------------------------------------------------------
# Observabilidad Azure — sustituye a `CWObserver` (ep.9) y
# `BatchPutLogEvents` con `LogsIngestionClient.upload`.
# ---------------------------------------------------------------------------

class AzureLogObserver:
    """Equivalente de `CWObserver`. Misma query semántica, dialecto KQL."""

    QUERY = (
        "CoT13_CL "
        "| where workflow_s =~ 'wait-cot-azure' "
        "| summarize avg(score_d) by iter_d "
        "| order by iter_d asc"
    )

    def __init__(self) -> None:
        self._cred = DefaultAzureCredential()
        self._ingest = LogsIngestionClient(
            endpoint=os.environ["AZURE_DC_ENDPOINT"],
            credential=self._cred,
        )
        self._query = LogsQueryClient(self._cred)
        self._rule = os.environ["AZURE_DC_RULE_ID"]
        self._stream = os.environ["AZURE_DC_STREAM"]

    def emit(self, records: Iterable[dict[str, Any]]) -> None:
        # LogsIngestionClient reemplaza BatchPutLogEvents de CW.
        # El rule ID + stream name = filtro IAM/RBAC (≠ IAM modelId AWS).
        self._ingest.upload(rule_id=self._rule,
                            stream_name=self._stream,
                            logs=list(records))

    def avg_score_by_iter(self) -> list[dict[str, Any]]:
        resp = self._query.query_workspace(
            os.environ["AZURE_LOG_WORKSPACE_ID"], self.QUERY, timespan="P1D")
        rows = [r.rows for r in resp.partial_tables] if resp.partial_tables else []
        return [{"iter": int(t[0]), "avg_score": float(t[1])}
                for tbl in rows for t in tbl]


# ---------------------------------------------------------------------------
# Reconstrucción y clasificación — mismo nombre que ep.9, mismo contrato.
# ---------------------------------------------------------------------------

def reconstruct_trace(observer: AzureLogObserver) -> list[dict[str, Any]]:
    return observer.avg_score_by_iter()


def classify_wait_quality(trace: list[dict[str, Any]]) -> str:
    """σ_score^(n=2) sigue siendo la métrica temprana, igual que en ep.9."""
    if not trace:
        return "insufficient"
    series = [p["avg_score"] for p in trace]
    sd = statistics.pstdev(series) if len(series) > 1 else 0.0
    monotone = all(series[i] <= series[i + 1] for i in range(len(series) - 1))
    if not monotone:
        return "broken"
    if len(series) >= 2 and sd > 0.15:
        return "broken"  # alerta PagerDuty análoga
    return "good"


# ---------------------------------------------------------------------------
# Checklist de producción Azure — paralelo al AWS de 8 puntos del ep.9.
# Cambian los ítems IAM/RBAC/PTU, NO la lógica.
# ---------------------------------------------------------------------------

def azure_produccion_checklist(cfg: AzureWaitConfig,
                               obs: AzureLogObserver) -> dict[str, bool]:
    q = bool(cfg.stop_sequences) and any(" " in s for s in cfg.stop_sequences)
    return {
        "stop_sequences_config_with_space": q,
        # WAIT_TOKEN vive ahora en App Config / Key Vault, no SSM Param Store.
        "wait_token_en_appconfig": bool(os.getenv("WAIT_TOKEN_PROVENANCE")),
        "scoring_timeout_ge_4x_streaming": cfg.request_timeout_s >= 4 * 10,
        # Cosmos DB TTL 365d (DynamoDB TTL en ep.9).
        "cosmos_ttl_365d": os.getenv("COSMOS_TTL_DAYS") == "365",
        "alarm_p95_sobre_sla_plus_2s": os.getenv("ALARM_P95_SLA_PLUS_2S") == "1",
        # Cost Management tag Pattern=CoT-13 (≠ Cost Anomaly Detection AWS).
        "cost_tag_Pattern_CoT13": os.getenv("AZURE_TAG_PATTERN") == "CoT-13",
        # RBAC scoped al deployment, no a la suscripción completa.
        "rbac_scoped_a_deployment": bool(os.getenv("RBAC_SCOPED_DEPLOYMENT")),
        # PTU (Provisioned Throughput Units) explícito en deployments FT.
        "ptu_configurado_en_ft_deployment": (
            os.getenv("AZURE_PTU_ENABLED") == "1"
        ),
        # desactivar coerción WAIT si reasoning_effort está activo.
        "wait_desactivado_con_reasoning_effort": (
            os.getenv("REASONING_EFFORT", "off") == "off"
        ),
    }


# ---------------------------------------------------------------------------
# main() — simétrico al cierre del ep.9: `Verdict: ... score: ...`
# Aquí, además, demuestramos el LogitsProcessor reabierto.
# ---------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("cot13.azure")

    cfg = _load_cfg()
    log.info("Azure endpoint=%s deployment=%s logprobs=%s",
             cfg.endpoint, cfg.model_deployment, cfg.logprobs)

    obs = AzureLogObserver()
    client = AzureCoTClient(cfg)

    if os.getenv("DRY_RUN") != "1":
        result = run_wait_loop(
            client, cfg,
            "Explica la ley r⁴ en dos frases y verifica la unidad.")
        print("Verdict (Azure):", result.verdict,
              "score:", round(result.best_score, 3),
              "iters:", result.iters,
              "x-ms-request-id:", result.request_id)

        # emitir traza mínima (Azure Monitor Logs Ingestion)
        obs.emit([{
            "workflow_s": "wait-cot-azure",
            "iter_d": result.iters,
            "score_d": result.best_score,
            "tokens_out_d": sum(len(t["text"].split()) for t in result.trace),
            "branch_id_s": "azure:main",
            "request_id_s": result.request_id,
        }])

        trace = reconstruct_trace(obs)
        quality = classify_wait_quality(trace)
        print("Checklist:", azure_produccion_checklist(cfg, obs))
        print("Trace quality:", quality)
    else:
        log.info("Dry-run: defina AZURE_*  (Entra ID via `az login`).")


if __name__ == "__main__":
    main()