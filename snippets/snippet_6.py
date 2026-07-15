class AzureCoTClient:
    def __init__(self, cfg, logger): self.cfg, self.logger = cfg, logger
    def run(self, prompt):
        r = run_wait_loop(self.cfg, prompt, self.logger)
        return {"verdict": r.verdict, "best_score": r.best_score,
                "branch_id": r.branch_id, "iter": r.iter, "run_id": r.run_id}