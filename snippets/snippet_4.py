@dataclass(frozen=True)
class AzureWaitConfig:
    deployment: str
    radii: tuple[float, ...]
    wait_token: str
    stop_sequences: tuple[str, ...]
    scorer_timeout_s: float = 30.0
    dce_endpoint: str = ""
    dcr_id: str = ""
    stream_table: str = "AppTraces"
    reasoning_config_active: bool = False