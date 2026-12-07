"""Static deployment checks; no live Docker or AWS connection is required."""
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_production_publishes_only_the_https_gateway_and_restarts_services():
    config = yaml.safe_load((ROOT / 'compose.production.yaml').read_text(encoding='utf-8'))
    services = config['services']
    assert set(services) == {'app', 'ollama', 'caddy'}
    assert services['caddy']['ports'] == ['80:80', '443:443']
    assert 'ports' not in services['app'] and 'ports' not in services['ollama']
    assert all(service['restart'] == 'unless-stopped' for service in services.values())
    assert services['app']['environment']['OLLAMA_BASE_URL'] == 'http://ollama:11434'
    assert '?Set your Aura' in services['app']['environment']['NEO4J_URI']
    assert services['caddy']['depends_on']['app']['condition'] == 'service_healthy'


def test_accounts_documents_embeddings_models_and_certificates_are_persistent():
    config = yaml.safe_load((ROOT / 'compose.production.yaml').read_text(encoding='utf-8'))
    services = config['services']
    assert services['app']['environment']['APP_ACCOUNT_DB'] == '/app/data/accounts.sqlite3'
    assert services['app']['environment']['CHROMA_PATH'] == '/app/data/chroma'
    assert 'app_data:/app/data' in services['app']['volumes']
    assert 'embedding_cache:/home/app/.cache/chroma' in services['app']['volumes']
    assert 'ollama_models:/root/.ollama' in services['ollama']['volumes']
    assert 'caddy_data:/data' in services['caddy']['volumes']
    assert './deploy/Caddyfile:/etc/caddy/Caddyfile:ro' in services['caddy']['volumes']
    for service in services.values():
        for mount in service.get('volumes', []):
            if not mount.startswith('./'):
                assert mount.split(':', 1)[0] in config['volumes']


def test_caddy_uses_required_hostname_and_internal_upstream():
    config = yaml.safe_load((ROOT / 'compose.production.yaml').read_text(encoding='utf-8'))
    assert '?Set APP_DOMAIN' in config['services']['caddy']['environment']['APP_DOMAIN']
    caddy = (ROOT / 'deploy' / 'Caddyfile').read_text(encoding='utf-8')
    assert '{$APP_DOMAIN}' in caddy and 'reverse_proxy app:8501' in caddy
    assert 'http://' not in caddy  # preserve automatic HTTPS
    guide = (ROOT / 'docs' / 'INDEPENDENT_DEPLOYMENT.md').read_text(encoding='utf-8')
    assert 'tools/manage_accounts.py password --username admin' in guide
    assert 'systemctl enable --now docker.service containerd.service' in guide
    assert 'config --quiet' in guide and 'No SSH tunnel is' in guide
