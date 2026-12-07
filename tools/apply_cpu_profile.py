"""Enable opt-in CPU queries on the VM; preserve secrets and back up .env."""
from pathlib import Path
import re
import shutil

root = Path(__file__).resolve().parents[1]
env = root / '.env'
if not env.is_file():
    raise SystemExit('Configure .env with your Aura credentials first.')
backup = root / '.env.before-cpu-profile'
if not backup.exists():
    shutil.copyfile(env, backup)
    backup.chmod(0o600)
text = env.read_text(encoding='utf-8')
for key, value in {'QUERY_PROFILE': 'cpu', 'QUERY_TIMEOUT_SECONDS': '300'}.items():
    pattern = rf'(?m)^{key}=.*$'
    if re.search(pattern, text):
        text = re.sub(pattern, f'{key}={value}', text)
    else:
        text = text.rstrip() + f'\n{key}={value}\n'
env.write_text(text, encoding='utf-8')
env.chmod(0o600)
print('CPU profile enabled. Model and database credentials preserved. Rebuild the app next.')
