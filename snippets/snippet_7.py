"""
Pattern 13 · Chain of Thought — Episodio 10 (Azure)
====================================================
Recap del ep.9: cerramos el bucle en AWS con BedrockWaitConfig + CWObserver y la
query canónica `fields @timestamp,branch_id,iter,score,tokens_out | stats avg/sd`.
Aquí lo reabrimos en Azure: AI Foundry Chat Completions + modelos custom fine-
tuneados SÍ exponen logprobs → LogitsProcessor del ep.6 vuelve a estar disponible,
pero el "instrumento único de aceptación" ahora vive en Log Analytics (tabla
`AppTraces` ingerida por un DCR custom-logs). La KQL siguiente es la equivalente
directa de la CloudWatch query del ep.9 y la usa `run_acceptance_loop`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from azure.core.exceptions import ClientError
from azure.identity import DefaultAzureCredential
from azure.monitor.query import LogsQueryClient, LogsQueryStatus

# ---------------------------------------------------------------------------
# 1) KQL canónica (cierre del bucle de aceptación) — equivalente directo de:
#    fields @timestamp,branch_id,iter,score,tokens_out
#    | filter workflow like /wait-cot/
#    | stats avg(score),stddev(score) by iter
#    | sort iter asc
# ---------------------------------------------------------------------------
ACCEPTANCE_KQL = """
AppTraces
| where TimeGenerated > ago(1h)
| where tostring(customDimensions.workflow) =~ "wait-cot"
| extend branch_id   = tostring(customDimensions.branch_id),
         iter        = toint(customDimensions.iter),
         score       = todouble(customDimensions.score),
         tokens_out  = toint(customDimensions.tokens_out)
| summarize avg_score = avg(score),
            sd_score  = stdevp(score),       // σ_score^(n=2) poblacional
            n_traces  = count(),
            p95_tok   = percentile(tokens_out, 95)
        by iter
| sort iter asc
""".strip()

# KQL auxiliar de alerta: σ en iter==2 por encima del umbral PagerDuty.
ALERT_KQL = """
AppTraces
| where TimeGenerated > ago(1h)
| where tostring(customDimensions.workflow) =~ "wait-cot"
| extend iter  = toint(customDimensions.iter),
         score = todouble(customDimensions.score)
| where iter == 2
| summarize sd_score = stdevp(score), n = count()
| where sd_score > 0.15 or n < 5
| project Reason = strcat("sd=", tostring(sd_score), " n=", tostring(n))
""".strip()

# ---------------------------------------------------------------------------
# 2) Mini-checklist Azure (8 puntos) — espejo de la AWS del ep.9
# ---------------------------------------------------------------------------
AZURE_PROD_CHECKLIST: tuple[str, ...] = (
    "DCR custom-logs con columna score:double y workflow:string",
    "AppInsights sampling=100% (SamplingPercentage=0 en ApplicationInsights.yaml)",
    "PTU provisionado para el deployment de fine-tune (evitar throttling PayGo)",
    "DefaultAzureCredential (managed identity) scoped a /endpoints/.../read",
    "ContentSafety opt-out en el deployment si reasoningConfig esta activo",
    "request-id propagado (customDimensions['x-request-id']) para correlación",
    "Alerta KQL sobre sigma iter==2 > 0.15 → Action Group PagerDuty",
    "Desactivar Wait cuando reasoningConfig.effort=high (idem AWS)",
)


# ---------------------------------------------------------------------------
# 3) Cliente mínimo sobre azure-monitor-query (sin tocar el LogitsProcessor;
#    ese vive en `azure_ai_foundry_logits.py`, ep.6 reabierto).
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class AcceptanceReport:
    avg_by_iter: dict[int, float]
    sd_by_iter: dict[int, float]
    n_by_iter: dict[int, int]
    p95_tokens_by_iter: dict[int, float]
    alert_reasons: list[str]

    @property
    def monotonic_avg(self) -> bool:
        iters = sorted(self.avg_by_iter)
        return all(
            self.avg_by_iter[a] <= self.avg_by_iter[b]
            for a, b in zip(iters, iters[1:])
        )

    @property
    def sigma_ok(self) -> bool:
        sd2 = self.sd_by_iter.get(2)
        n2 = self.n_by_iter.get(2, 0)
        return sd2 is not None and n2 >= 5 and sd2 < 0.15

    @property
    def verdict(self) -> str:
        return "GO" if (self.monotonic_avg and self.sigma_ok and not self.alert_reasons) else "NO-GO"


class LogAnalyticsQuerier:
    """Wrapper delgado sobre `LogsQueryClient`. Sin secretos en código."""

    def __init__(
        self,
        workspace_id: str | None = None,
        credential: Any | None = None,
    ) -> None:
        self.workspace_id = workspace_id or os.environ["LOG_ANALYTICS_WORKSPACE_ID"]
        self._cred = credential or DefaultAzureCredential()
        self._client = LogsQueryClient(self._cred)

    def _run(self, kql: str, lookback: timedelta = timedelta(hours=1)) -> list[dict[str, Any]]:
        try:
            resp = self._client.query_workspace(
                workspace_id=self.workspace_id,
                query=kql,
                timespan=lookback,
            )
        except ClientError as exc:
            raise RuntimeError(f"Log Analytics query failed: {exc.message}") from exc

        if resp.status == LogsQueryStatus.PARTIAL:
            errs = "; ".join(str(e) for e in resp.partial_error or [])
            raise RuntimeError(f"Partial failure: {errs}")
        if resp.status == LogsQueryStatus.FAILURE:
            raise RuntimeError("KQL failure (sin tablas coincidentes o sintaxis).")
        return [row._asdict() if hasattr(row, "_asdict") else dict(row)
                for tbl in resp.tables for row in tbl.rows]

    def acceptance_report(self, lookback: timedelta = timedelta(hours=1)) -> AcceptanceReport:
        rows = self._run(ACCEPTANCE_KQL, lookback)
        avg, sd, n, p95 = {}, {}, {}, {}
        for r in rows:
            it = int(r["iter"])
            avg[it] = float(r["avg_score"])
            sd[it]  = float(r["sd_score"])
            n[it]   = int(r["n_traces"])
            p95[it] = float(r["p95_tok"])

        alerts = [str(r["Reason"]) for r in self._run(ALERT_KQL, lookback)]
        return AcceptanceReport(avg, sd, n, p95, alerts)


# ---------------------------------------------------------------------------
# 4) Cierre: el mismo "instrumento único" del ep.9, ahora en Log Analytics.
# ---------------------------------------------------------------------------
def run_acceptance_loop(
    workflow: str = "wait-cot",
    *,
    lookback: timedelta = timedelta(hours=1),
) -> AcceptanceReport:
    """
    Equivalente Azure de la CloudWatch del ep.9. Llamar tras un run de
    `AzCoTClient.run(...)` (LogitsProcessor reabierto) y comparar contra
    `produccion_checklist` para emitir veredicto.
    """
    if workflow != "wait-cot":
        raise ValueError("Este cierre de bucle está cableado a wait-cot.")
    return LogAnalyticsQuerier().acceptance_report(lookback)


def main() -> None:
    # Dry-run si no hay workspace configurado (paridad con el ep.9).
    if "LOG_ANALYTICS_WORKSPACE_ID" not in os.environ:
        print("(Dry-run: defina LOG_ANALYTICS_WORKSPACE_ID para consultar Log Analytics.)")
        print("KQL aceptación:\n", ACCEPTANCE_KQL)
        print("\nKQL alerta:\n", ALERT_KQL)
        print("\nChecklist Azure ({} pts):".format(len(AZURE_PROD_CHECKLIST)))
        for i, item in enumerate(AZURE_PROD_CHECKLIST, 1):
            print(f"  {i}. {item}")
        return

    report = run_acceptance_loop()
    print("avg_by_iter:", {k: round(v, 3) for k, v in report.avg_by_iter.items()})
    print("sd_by_iter :", {k: round(v, 3) for k, v in report.sd_by_iter.items()})
    print("n_by_iter  :", report.n_by_iter)
    print("monotonic_avg:", report.monotonic_avg, "| sigma_ok:", report.sigma_ok)
    print("Verdict:", report.verdict, "| alertas:", report.alert_reasons or "ninguna")


if __name__ == "__main__":
    main()