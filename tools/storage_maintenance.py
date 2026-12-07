"""Inspect deployment leftovers; remove only explicitly named verified copies.

Run on the EC2 host, not in the app container. The default is read-only. This
tool never deletes application data, Docker images, Docker volumes or models.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import zipfile

DEFAULT_HOME = Path('/home/ubuntu')
STAGE_NAME = re.compile(r'website-stage-\d{8}T\d{6}Z\Z')
BACKUP_NAME = re.compile(r'website-\d{8}T\d{6}Z\Z')
SHA256 = re.compile(r'[a-f0-9]{64}\Z')
MAX_ENTRIES = 50_000


class CleanupRefused(ValueError):
    """A requested path could not be proved to be an expendable deployment copy."""


def _linked(path):
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, 'st_file_attributes', 0) & 0x400)


def _tree_files(path):
    """Do not follow symlinks, junctions or other Windows reparse points."""
    if _linked(path):
        raise CleanupRefused('Symbolic links and reparse points are never cleanup targets')
    files = []
    entries = 0
    for base, directories, names in os.walk(path, followlinks=False):
        for name in directories + names:
            entries += 1
            if entries > MAX_ENTRIES:
                raise CleanupRefused('Directory exceeds the bounded inspection limit')
            child = Path(base) / name
            if _linked(child):
                raise CleanupRefused('A directory contains a link or reparse point')
            if child.is_file():
                files.append(child)
    return files


def _digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for piece in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(piece)
    return hasher.hexdigest()


def _relative_file(name):
    if not isinstance(name, str) or not name or '\\' in name or ':' in name:
        raise CleanupRefused('Invalid source-manifest path')
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in ('', '.', '..') for part in name.split('/')):
        raise CleanupRefused('Invalid source-manifest path')
    return Path(*path.parts)


def _manifest(root):
    path = root / 'SOURCE_MANIFEST.json'
    if not path.is_file() or _linked(path):
        raise CleanupRefused('A regular source manifest is required')
    if path.stat().st_size > 1024 * 1024:
        raise CleanupRefused('Source manifest is too large')
    data = json.loads(path.read_text(encoding='utf-8'))
    files = data.get('files') if isinstance(data, dict) else None
    if not isinstance(files, dict) or not 1 <= len(files) <= 2000:
        raise CleanupRefused('Invalid source manifest file list')
    for name, expected in files.items():
        rel = _relative_file(name)
        if not isinstance(expected, str) or not SHA256.fullmatch(expected):
            raise CleanupRefused('Invalid source manifest hash')
        target = root / rel
        if not target.resolve().is_relative_to(root.resolve()) or not target.is_file() or _linked(target):
            raise CleanupRefused('Manifest file is missing or escapes its source directory')
        if _digest(target) != expected:
            raise CleanupRefused('Source manifest does not match file content')
    return files


class StorageMaintenance:
    def __init__(self, home=DEFAULT_HOME):
        self.home = Path(home).absolute()
        if not self.home.is_dir() or _linked(self.home):
            raise CleanupRefused('A regular existing EC2 home directory is required')
        self.home = self.home.resolve()
        self.project = self.home / 'working_project'
        self.backups = self.home / 'graphbot-backups'

    @staticmethod
    def _direct_child(parent, name, pattern):
        if not isinstance(name, str) or not pattern.fullmatch(name):
            raise CleanupRefused('Only exact generated deployment directory names are accepted')
        if not parent.is_dir() or _linked(parent):
            raise CleanupRefused('Cleanup parent is missing or is a link')
        target = parent / name
        resolved = target.resolve()
        if resolved.parent != parent.resolve() or not target.is_dir() or _linked(target):
            raise CleanupRefused('Cleanup target must be a regular direct child of its fixed parent')
        return resolved

    def _stage(self, name):
        target = self._direct_child(self.home, name, STAGE_NAME)
        entries = _tree_files(target)
        if {item.name for item in target.iterdir()} != {'working_project'}:
            raise CleanupRefused('Stage contains unmanaged files')
        staged = target / 'working_project'
        expected = _manifest(staged)
        actual_names = {p.relative_to(staged).as_posix() for p in entries}
        if actual_names != set(expected) | {'SOURCE_MANIFEST.json'}:
            raise CleanupRefused('Stage contains files outside its verified source manifest')
        if _linked(self.project) or _manifest(self.project) != expected:
            raise CleanupRefused('Stage is not identical to the current verified project source')
        return target, sum(path.stat().st_size for path in entries)

    def _backup(self, name):
        target = self._direct_child(self.backups, name, BACKUP_NAME)
        entries = _tree_files(target)
        if {item.name for item in target.iterdir()} != {'previous-source.zip', 'private.env', 'app-data'}:
            raise CleanupRefused('Backup does not match the generated recovery-backup structure')
        if not (target / 'app-data').is_dir() or not any((target / 'app-data').iterdir()):
            raise CleanupRefused('Backup app-data copy is missing or empty')
        if not (target / 'private.env').is_file():
            raise CleanupRefused('Backup private configuration is missing')
        with zipfile.ZipFile(target / 'previous-source.zip') as archive:
            members = archive.infolist()
            if not members or len(members) > 2000 or sum(m.file_size for m in members) > 100 * 1024 * 1024:
                raise CleanupRefused('Backup source archive exceeds validation bounds')
            for member in members:
                _relative_file(member.filename.rstrip('/'))
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise CleanupRefused('Backup source archive contains a symbolic link')
            if archive.testzip() is not None:
                raise CleanupRefused('Backup source archive failed its integrity check')
        return target, sum(path.stat().st_size for path in entries)

    def inventory(self):
        items = []
        valid_backups = []
        stage_names = sorted(p.name for p in self.home.iterdir() if STAGE_NAME.fullmatch(p.name))
        backup_names = (sorted(p.name for p in self.backups.iterdir() if BACKUP_NAME.fullmatch(p.name))
                        if self.backups.is_dir() and not _linked(self.backups) else [])
        for kind, names, inspect in (('stage', stage_names, self._stage), ('backup', backup_names, self._backup)):
            for name in names:
                row = {'kind': kind, 'name': name, 'eligible': False, 'bytes': None}
                try:
                    path, size = inspect(name)
                    row.update(path=str(path), bytes=size, eligible=True, reason='Verified generated copy')
                    if kind == 'backup':
                        valid_backups.append(name)
                except (CleanupRefused, OSError, ValueError, KeyError, zipfile.BadZipFile):
                    row['reason'] = 'Retained: verification failed or directory is unmanaged'
                items.append(row)
        protected = {max(valid_backups)} if valid_backups else set()
        receipt = self.home / 'website-upgrade-receipt.json'
        try:
            if receipt.is_file() and not _linked(receipt) and receipt.stat().st_size <= 1024 * 1024:
                data = json.loads(receipt.read_text())
                if data.get('status') == 'deployed' and data.get('health') == 'ok':
                    path = Path(data['backup'])
                    if path.resolve().parent == self.backups.resolve() and BACKUP_NAME.fullmatch(path.name):
                        protected.add(path.name)
        except (OSError, ValueError, KeyError, TypeError):
            pass
        for row in items:
            if row['kind'] == 'backup' and row['name'] in protected:
                row.update(eligible=False, reason='Protected: newest valid or deployed recovery backup')
        return {'home': str(self.home), 'mode': 'inspect', 'candidates': items,
                'protected_backups': sorted(protected),
                'untouched': ['working_project', 'Docker images and build cache', 'Docker volumes',
                              'model weights', 'Chroma and Neo4j data', 'account database', 'benchmark results']}

    def clean(self, *, stages=(), backups=(), apply=False):
        requested = {('stage', name) for name in stages} | {('backup', name) for name in backups}
        if not requested:
            raise CleanupRefused('Name at least one exact stage or backup directory')
        report = self.inventory()
        rows = {(r['kind'], r['name']): r for r in report['candidates']}
        for key in requested:
            if key not in rows or not rows[key]['eligible']:
                raise CleanupRefused('Requested cleanup target is unverified, protected or outside the allowlist')
        selected = [rows[key] for key in sorted(requested)]
        report.update(mode='apply' if apply else 'dry-run', selected=selected, removed=[])
        if apply:
            for row in selected:
                # Revalidate the target and recovery protection immediately before
                # recursive removal. Resolved targets stay inside their fixed parent.
                current = {(r['kind'], r['name']): r for r in self.inventory()['candidates']}
                key = (row['kind'], row['name'])
                if key not in current or not current[key]['eligible']:
                    raise CleanupRefused('Cleanup state changed; no further directories removed')
                inspect = self._stage if row['kind'] == 'stage' else self._backup
                target, _ = inspect(row['name'])
                parent = self.home if row['kind'] == 'stage' else self.backups.resolve()
                if target.parent != parent or not target.is_relative_to(parent):
                    raise CleanupRefused('Resolved cleanup target escapes its intended parent')
                shutil.rmtree(target)
                report['removed'].append({'kind': row['kind'], 'name': row['name']})
        return report


def docker_inventory():
    """Inspect only; no prune, image removal or volume mutations are implemented."""
    output = {}
    for label, command in (
        ('disk_usage', ['docker', 'system', 'df']),
        ('images', ['docker', 'image', 'ls', '--no-trunc', '--format', '{{json .}}']),
        ('containers', ['docker', 'ps', '--all', '--no-trunc', '--format', '{{json .}}']),
    ):
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
            output[label] = {'available': result.returncode == 0, 'output': result.stdout[:30_000]}
        except (OSError, subprocess.TimeoutExpired):
            output[label] = {'available': False}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', choices=('inspect', 'clean'), default='inspect')
    parser.add_argument('--stage', action='append', default=[], help='Exact website-stage-TIMESTAMP directory')
    parser.add_argument('--backup', action='append', default=[], help='Exact website-TIMESTAMP recovery directory')
    parser.add_argument('--apply', action='store_true', help='Actually remove the named eligible copies')
    parser.add_argument('--docker', action='store_true', help='Also inspect Docker disk usage, images and containers')
    args = parser.parse_args()
    if args.action == 'inspect' and (args.apply or args.stage or args.backup):
        parser.error('Use clean with exact names; inspect never removes anything')
    try:
        maintenance = StorageMaintenance()
        report = (maintenance.clean(stages=args.stage, backups=args.backup, apply=args.apply)
                  if args.action == 'clean' else maintenance.inventory())
        if args.docker:
            report['docker'] = docker_inventory()
    except (CleanupRefused, OSError, ValueError, zipfile.BadZipFile):
        parser.exit(2, 'Cleanup refused: a target could not be verified. Private file contents were not displayed.\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
