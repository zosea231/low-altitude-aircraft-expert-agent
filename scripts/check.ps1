$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$condaPy = "C:\Users\26679\anaconda3\envs\lowaltitude-agent\python.exe"
$py = if (Test-Path $condaPy) { $condaPy } else { "python" }

& $py -c "import ast, pathlib; files=[p for r in ('src','scripts','tests') for p in pathlib.Path(r).rglob('*.py')]; [ast.parse(p.read_text(encoding='utf-8')) for p in files]; print(f'AST OK: {len(files)} files')"
& $py -m unittest discover -s tests -v
& $py -c "import sys; sys.path.insert(0,'src'); from lowalt_qa.config import Settings; from lowalt_qa.schemas import load_knowledge; from lowalt_qa.ingest import validate_knowledge_base; s=Settings.from_env(); res=validate_knowledge_base(load_knowledge(s.knowledge_path)); print('KB VALIDATION OK:', res)"
