"""Start the API on 127.0.0.1. Usage: python -m text2sql.serving [--base] [--port 8000]"""

import argparse
import sys
from pathlib import Path

from text2sql.config import load_toml
from text2sql.data.spider import load_schemas
from text2sql.paths import CONFIGS_DIR, ROOT
from text2sql.serving.app import Limits, create_app
from text2sql.serving.backend import ModelBackend, allowed_databases


def build(config_path: Path, use_adapter: bool):
    raw = load_toml(config_path)
    adapter = ROOT / raw["adapter"] if use_adapter else None
    if adapter and not (adapter / "adapter_config.json").exists():
        sys.exit(f"adapter not found at {raw['adapter']}; run with --base or download it")
    db_paths = allowed_databases(raw, ROOT / raw["db_root"])
    schemas = load_schemas()
    return create_app(lambda: ModelBackend(config_path, adapter), schemas, db_paths,
                      Limits(**raw.get("limits", {})))


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "serve.toml")
    parser.add_argument("--base", action="store_true", help="serve the base model, no adapter")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(build(args.config, not args.base), host="127.0.0.1", port=args.port,
                log_level="info", server_header=False)


if __name__ == "__main__":
    main()
