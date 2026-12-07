#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON_CMD="${PYTHON_CMD:-python}"
"$PYTHON_CMD" -c "import ast, pathlib; files=[p for r in ('src','scripts','tests') for p in pathlib.Path(r).rglob('*.py')]; [ast.parse(p.read_text(encoding='utf-8')) for p in files]; print(f'AST OK: {len(files)} files')"
"$PYTHON_CMD" -m unittest discover -s tests -v
"$PYTHON_CMD" -c "import sys; sys.path.insert(0,'src'); from lowalt_qa.config import Settings; from lowalt_qa.schemas import load_knowledge; from lowalt_qa.ingest import validate_knowledge_base; s=Settings.from_env(); res=validate_knowledge_base(load_knowledge(s.knowledge_path)); print('KB VALIDATION OK:', res)"
