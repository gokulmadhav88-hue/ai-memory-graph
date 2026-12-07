"""Run on EC2 only. Preserve private settings while selecting the requested CPU model."""
from pathlib import Path
from shutil import copy2

root = Path(__file__).resolve().parents[1]
env = root / '.env'
backup = root / '.env.before-live-demo'
if not backup.exists():
    copy2(env, backup)
    backup.chmod(0o600)
updates = {'LLM_PROVIDER': 'ollama', 'LLM_MODEL': 'qwen2.5:3b',
           'QUERY_PROFILE': 'cpu', 'QUERY_TIMEOUT_SECONDS': '300',
           'OLLAMA_EXTRACTION_SCHEMA': '1',
           'APP_DEFAULT_WORKSPACE': 'cloud', 'APP_SHOW_BENCHMARK': '0'}
for agent in ('QUERY', 'EXTRACTION', 'GRAPH', 'REASONING', 'CRITIC'):
    updates[agent + '_MODEL'] = 'qwen2.5:3b'
    updates[agent + '_PROVIDER'] = 'ollama'
lines, seen = [], set()
for line in env.read_text().splitlines():
    key = line.split('=', 1)[0].strip()
    if key in updates:
        if key not in seen:
            lines.append(key + '=' + updates[key])
            seen.add(key)
    else:
        lines.append(line)
lines.extend(k + '=' + v for k, v in updates.items() if k not in seen)
env.write_text('\n'.join(lines) + '\n')
env.chmod(0o600)
print({'model': updates['LLM_MODEL'], 'cloud_only': True, 'benchmark_hidden_for_demo': True})
