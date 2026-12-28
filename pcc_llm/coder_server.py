"""The DeepSeek-Coder route, isolated from the llama2.c compiler closure."""

from __future__ import annotations

from pcc_gateway.server import GatewayServer

from pcc_llm.chat_server import ChatRoutes
from pcc_llm.chat_worker import EngineWorker
from pcc_llm.coder_engine import CoderEngine


class CoderWorker(EngineWorker):
    def __init__(self, model_id: str, directory: str, window: int, budget_bytes: int) -> None:
        super().__init__(model_id, directory + "/model.safetensors", directory)
        self.config_path = directory + "/config.json"
        self.window = window
        self.budget_bytes = budget_bytes

    def open_engine(self) -> CoderEngine:
        return CoderEngine(self.config_path, self.checkpoint, self.window,
                           budget_bytes=self.budget_bytes, tokenizer_dir=self.tokenizer)


def build_coder_server(directory: str, window: int, budget_bytes: int, port: int) -> GatewayServer:
    worker = CoderWorker("deepseek-coder-1.3b-instruct", directory, window, budget_bytes)
    return GatewayServer(ChatRoutes(worker).app(), host="127.0.0.1", port=port, carrier_count=1)
