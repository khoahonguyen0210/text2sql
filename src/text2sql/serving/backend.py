from dataclasses import asdict
from pathlib import Path

from text2sql.config import generation_config
from text2sql.data.schema import Schema
from text2sql.data.spider import database_path, load_questions
from text2sql.paths import PROCESSED_DIR
from text2sql.serving.app import Backend, Generated
from text2sql.serving.schemas import ModelInfo


class ModelBackend(Backend):
    def __init__(self, config_path: Path, adapter: Path | None):
        from text2sql.models.generate import Decoding, Generator
        from text2sql.models.loading import ModelSpec

        self.cfg = generation_config(config_path)
        spec = ModelSpec(self.cfg.model.id, self.cfg.model.revision, self.cfg.model.dtype,
                         str(adapter) if adapter else None)
        self.generator = Generator(spec, Decoding(**asdict(self.cfg.decoding)))
        self.info = ModelInfo(id=spec.model_id, revision=spec.revision,
                              adapter=adapter.name if adapter else None,
                              prompt_version=self.cfg.prompt.version)

    def generate(self, question: str, schema: Schema) -> Generated:
        from text2sql.models.prompt import build_messages

        out = self.generator.generate([build_messages(question, schema, self.cfg.prompt)])[0]
        return Generated(out.text, out.prompt_tokens, out.completion_tokens, out.latency_ms)


def allowed_databases(raw: dict, db_root: Path) -> dict[str, Path]:
    if raw.get("databases") == "dev":
        names = {e.db_id for e in load_questions(PROCESSED_DIR / "dev_questions.jsonl")}
    else:
        names = set(raw["databases"])
    return {name: database_path(name, db_root) for name in sorted(names)}
