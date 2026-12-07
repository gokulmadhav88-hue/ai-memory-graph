# Bounded storage maintenance

The AWS and public HTTPS compose files cap each container's JSON logs at three
10 MB files. Recreate the affected containers when deploying the changed compose
settings; existing container settings do not change just by editing YAML.

Run the maintenance helper **on the EC2 host**, from the project directory. Its
default action is read-only and prints names, verification status and byte counts;
it never prints private environment values or document contents:

```bash
sudo python3 tools/storage_maintenance.py inspect --docker
```

The optional Docker section lists disk usage, images and containers. It makes no
Docker changes. Keep the current app image, one known rollback image, active
containers, named volumes, model weights and embedding caches. This helper does
not implement image removal, build-cache pruning or volume deletion. Do not use
`docker compose down -v` or a broad `docker system prune -a` for this maintenance.

Extracted deployment stages are disposable only after the helper verifies every
manifest hash, finds no extra files/links and proves that their source matches
the current project manifest and files. Inspect first, then use an **exact name**
from the candidate report. These example names must be replaced with the real
eligible names printed by inspect:

```bash
sudo python3 tools/storage_maintenance.py clean --stage website-stage-20261101T010000Z
sudo python3 tools/storage_maintenance.py clean --stage website-stage-20261101T010000Z --apply
```

The first command is still a dry run. Only the second can remove the selected
directory. No glob, path traversal, symlink or arbitrary directory is accepted.

Recovery backup cleanup is also explicit:

```bash
sudo python3 tools/storage_maintenance.py clean --backup website-20261030T010000Z
sudo python3 tools/storage_maintenance.py clean --backup website-20261030T010000Z --apply
```

The newest structurally valid recovery backup is always retained. A backup named
by the successful deployment receipt is retained too. Backup validation checks
the generated directory structure, a nonempty app-data copy and source ZIP CRCs;
it is not a restore test or proof that Neo4j and Chroma are mutually consistent.
Any unverified backup is retained for review. Do not remove the last proven
recovery copy. Keep the graph/account/vector recovery mappings together and
retain an Aura export separately using the plan's supported method.

Application databases, uploaded documents, benchmark results and model volumes
are outside the helper's deletion allowlist. Old disposable benchmark scopes
should be removed through the benchmark's scoped cleanup control, preserving
the final report. Deleting files frees space inside the provisioned disk; it does
not itself shrink an EBS volume or change its provisioned-capacity bill.
