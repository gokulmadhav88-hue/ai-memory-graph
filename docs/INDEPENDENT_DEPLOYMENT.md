# Run the website without keeping a terminal open

`compose.production.yaml` runs the app and model in the background on AWS. Caddy
provides a normal HTTPS address. Closing SSH, closing the laptop, or rebooting
the VM does not intentionally stop the app. The EC2 instance itself must remain
running; stopping or terminating it takes the website offline. AWS is currently
disconnected, so this configuration has been prepared locally rather than applied.

This is the next deployment after local testing. Use this Compose file **alone**,
not layered over the tunnel configuration. Neo4j remains in Aura, Chroma and the
SQLite account database remain in the persistent app volume, and Ollama remains
private inside the Docker network. One app process owns embedded Chroma; this
configuration does not run multiple app replicas.

## Prepare the address and configuration

Use a domain or subdomain you control, such as `chat.your-domain.com`. Point its DNS
`A` record at the VM's public IPv4 address. A stable address avoids changing DNS
after the instance stops and starts; check your AWS account's cost before assigning
one. Remove an incorrect `AAAA` record if the VM does not have working IPv6.

On the AWS security group, allow incoming TCP **80** and **443** for web traffic.
Keep SSH/TCP **22** restricted to your own address. Keep **8501**, **11434**, **7474**
and **7687** closed to the public. Apply matching rules to any host firewall.
Only Caddy publishes web ports; it forwards requests and WebSockets to Streamlit.

Caddy needs the domain to resolve to this host and ports 80/443 to be reachable
to obtain its certificate. It then renews certificates and redirects HTTP to
HTTPS automatically. See the [Caddy HTTPS guide](https://caddyserver.com/docs/quick-starts/https)
and [automatic HTTPS documentation](https://caddyserver.com/docs/automatic-https).

Run the following **on the EC2 host**, in the existing project directory. Keeping
the directory and Compose project name preserves the names of the existing
`app_data`, `ollama_models` and `embedding_cache` volumes. If the old commands used
`-p some-name` or `COMPOSE_PROJECT_NAME`, use exactly that project name for every
new command too. Back up existing data before changing deployments.

```bash
sudo systemctl enable --now docker.service containerd.service
test -f .env || cp deploy/production.env.example .env
chmod 600 .env
nano .env
```

If `.env` already exists, **edit it instead of copying over it**. Set `APP_DOMAIN`
to the hostname only, without `https://`. Preserve your private Aura URI, username
and password and your selected model. Keep `.env` outside GitHub. The model in the
example is the small CPU trial model; choose hardware and model size separately.

## Start privately and change the test password

Leave public ports closed until the password is changed. `admin` / `admin` is
only the requested temporary test account. The built-in database login is always
required, including when `APP_AUTH_REQUIRED=0`; that setting controls optional OIDC.

```bash
sudo docker compose -f compose.production.yaml config --quiet
sudo docker compose -f compose.production.yaml up -d ollama
sudo docker compose -f compose.production.yaml exec ollama ollama pull qwen2.5:3b
sudo docker compose -f compose.production.yaml up -d --build app
sudo docker compose -f compose.production.yaml exec -it app python tools/manage_accounts.py password --username admin
sudo docker compose -f compose.production.yaml exec app python -m src.cli warmup
```

The password command prompts privately and requires confirmation. It changes the
stored password hash; it does not put your password in shell history. If you set
a different `LLM_MODEL`, pull that exact model instead of `qwen2.5:3b`.

After changing the password and applying the web/DNS rules above:

```bash
sudo docker compose -f compose.production.yaml up -d caddy
sudo docker compose -f compose.production.yaml ps
sudo docker compose -f compose.production.yaml logs --tail=80 caddy
curl -I https://chat.your-domain.com
```

Replace the example hostname in the last command. Open that same HTTPS URL from
your browser and sign in with `admin` and the changed password. No SSH tunnel is
needed. Test an upload, a normal chat, sign out/in, restored history and graph,
and graph deletion from a test workspace before relying on this deployment.

`up -d` detaches the services from the terminal. Docker starts at host boot, and
the services use `restart: unless-stopped`. A container explicitly stopped by an
administrator remains stopped until started again. These restart policies recover
exited containers; a failed health check alone does not restart a hung process.
See [Docker boot setup](https://docs.docker.com/engine/install/linux-postinstall/)
and [restart policies](https://docs.docker.com/engine/containers/start-containers-automatically/).

## Check, update and recover

Check the public URL from another device and verify it still works after you close
SSH. During a maintenance window, reboot the VM, wait for its checks to pass, and
verify the HTTPS URL and saved account/workspace again. This remains a single-VM
deployment: host, disk, model service or Aura outages can still interrupt it.

```bash
sudo docker compose -f compose.production.yaml ps
sudo docker compose -f compose.production.yaml logs --tail=100 app
sudo docker compose -f compose.production.yaml restart app
```

For a reviewed code update, fetch the intended GitHub commit on the VM, then run:

```bash
sudo docker compose -f compose.production.yaml up -d --build app
```

Database/model volumes survive an app rebuild. Do not use `down -v`, remove these
volumes, or delete the EBS volume when you intend to preserve users and documents.
Keep the Caddy data volume too, so certificates and account keys survive restarts.
Code updates and data backups have different purposes: never commit SQLite,
Chroma, document content, model files or credentials to GitHub.

Container logs are capped at three 10 MB files per service. For verified cleanup
of disposable deployment stages and old recovery copies, use the read-only-first
[storage maintenance guide](STORAGE_MAINTENANCE.md). Persistent user data and
model volumes remain outside that cleanup tool's allowlist.

For a consistent local app-data backup, stop the app briefly, copy its data, and
start it again. Run these on the host; use a new backup directory name each time:

```bash
mkdir -p backups
sudo docker compose -f compose.production.yaml stop app
sudo docker compose -f compose.production.yaml cp app:/app/data backups/app-data-2026-10-31
sudo docker compose -f compose.production.yaml start app
```

The copy contains sensitive account and document data; store it privately. Neo4j
Aura data must be backed up separately using your Aura plan's supported export or
backup procedure. The graph inspector can export the displayed graph for testing,
but that display export is not a database backup. A recovery plan must preserve
both the account/workspace mapping and its matching Neo4j/Chroma data.
