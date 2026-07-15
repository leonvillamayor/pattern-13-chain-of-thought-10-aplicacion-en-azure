class LogAnalyticsTraceLogger:
    def __init__(self, endpoint: str, dcr_id: str, stream: str = "CustomAppTraces"):
        cred = DefaultAzureCredential()
        self._cli = LogsIngestionClient(endpoint=endpoint, credential=cred)
        self._dcr, self._stream = dcr_id, stream

    def emit(self, run_id, branch_id, iter_idx, score, tokens_out, latency_ms,
             workflow="wait-cot"):
        record = [{
            "TimeGenerated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "workflow": workflow, "run_id": run_id,
            "branch_id": branch_id, "iter": iter_idx,
            "score": score, "tokens_out": tokens_out, "latency_ms": latency_ms,
        }]
        self._cli.upload(rule_id=self._dcr, stream_name=self._stream, logs=record)