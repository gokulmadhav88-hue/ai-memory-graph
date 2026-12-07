"""Maintenance cannot escape its generated-copy allowlist or erase recovery data."""
import hashlib
import json
from pathlib import Path
import zipfile

import pytest
import yaml

from tools.storage_maintenance import CleanupRefused, StorageMaintenance


def source(root, text='verified source'):
    (root / 'src').mkdir(parents=True)
    (root / 'src' / 'app.py').write_text(text, encoding='utf-8')
    manifest = {'files': {'src/app.py': hashlib.sha256(text.encode()).hexdigest()}}
    (root / 'SOURCE_MANIFEST.json').write_text(json.dumps(manifest), encoding='utf-8')


def stage(home, stamp='20261101T010000Z'):
    target = home / ('website-stage-' + stamp)
    source(target / 'working_project')
    return target


def backup(home, stamp):
    target = home / 'graphbot-backups' / ('website-' + stamp)
    (target / 'app-data').mkdir(parents=True)
    (target / 'app-data' / 'saved.json').write_text('{"saved":true}')
    (target / 'private.env').write_text('PRIVATE_TEST_VALUE=preserve')
    with zipfile.ZipFile(target / 'previous-source.zip', 'w') as archive:
        archive.writestr('src/app.py', 'previous source')
    return target


@pytest.fixture
def home(tmp_path):
    source(tmp_path / 'working_project')
    return tmp_path


def test_stage_cleanup_is_dry_run_by_default_and_keeps_live_source(home):
    target = stage(home)
    maintenance = StorageMaintenance(home)
    report = maintenance.clean(stages=[target.name])
    assert report['mode'] == 'dry-run' and not report['removed']
    assert target.exists()
    applied = maintenance.clean(stages=[target.name], apply=True)
    assert applied['removed'] == [{'kind': 'stage', 'name': target.name}]
    assert not target.exists()
    assert (home / 'working_project' / 'src' / 'app.py').read_text() == 'verified source'


@pytest.mark.parametrize('name', ['../working_project', 'working_project', '/home/ubuntu',
                                  'website-stage-20261101T010000Z/../working_project', '*'])
def test_traversal_and_non_allowlisted_targets_are_refused(home, name):
    with pytest.raises(CleanupRefused):
        StorageMaintenance(home).clean(stages=[name], apply=True)
    assert (home / 'working_project').exists()


def test_all_requested_targets_validate_before_any_removal(home):
    target = stage(home)
    with pytest.raises(CleanupRefused):
        StorageMaintenance(home).clean(stages=[target.name, 'working_project'], apply=True)
    assert target.exists()


@pytest.mark.parametrize('change', ['tampered_stage', 'changed_live_source', 'extra_file', 'bad_manifest'])
def test_unproved_stage_is_retained(home, change):
    target = stage(home)
    staged = target / 'working_project'
    if change == 'tampered_stage':
        (staged / 'src' / 'app.py').write_text('tampered')
    elif change == 'changed_live_source':
        (home / 'working_project' / 'src' / 'app.py').write_text('newer unmanifested source')
    elif change == 'extra_file':
        (staged / 'user-upload.txt').write_text('must not be discarded')
    else:
        (staged / 'SOURCE_MANIFEST.json').write_text('{"files":{"../../outside":"' + '0' * 64 + '"}}')
    maintenance = StorageMaintenance(home)
    assert not maintenance.inventory()['candidates'][0]['eligible']
    with pytest.raises(CleanupRefused):
        maintenance.clean(stages=[target.name], apply=True)
    assert target.exists()


def test_linked_stage_is_never_a_cleanup_candidate(home, monkeypatch):
    import tools.storage_maintenance as module
    target = stage(home)
    real = module._linked
    monkeypatch.setattr(module, '_linked', lambda path: Path(path) == target or real(path))
    with pytest.raises(CleanupRefused):
        StorageMaintenance(home).clean(stages=[target.name], apply=True)
    assert target.exists()


def test_newest_valid_and_receipt_recovery_backups_are_protected(home):
    old = backup(home, '20261030T010000Z')
    newest = backup(home, '20261101T010000Z')
    (home / 'website-upgrade-receipt.json').write_text(json.dumps(
        {'status': 'deployed', 'health': 'ok', 'backup': str(old)}))
    maintenance = StorageMaintenance(home)
    assert maintenance.inventory()['protected_backups'] == [old.name, newest.name]
    for target in (old, newest):
        with pytest.raises(CleanupRefused):
            maintenance.clean(backups=[target.name], apply=True)
        assert target.exists()


def test_only_explicit_old_valid_backup_can_be_removed(home):
    old = backup(home, '20261030T010000Z')
    newest = backup(home, '20261101T010000Z')
    live_data = home / 'working_project' / 'data'
    live_data.mkdir()
    (live_data / 'accounts.sqlite3').write_bytes(b'keep the live database')
    report = StorageMaintenance(home).clean(backups=[old.name], apply=True)
    assert report['removed'] == [{'kind': 'backup', 'name': old.name}]
    assert not old.exists() and newest.exists()
    assert (live_data / 'accounts.sqlite3').read_bytes() == b'keep the live database'


def test_invalid_newer_backup_does_not_displace_last_valid_recovery(home):
    valid = backup(home, '20261030T010000Z')
    broken = backup(home, '20261101T010000Z')
    (broken / 'previous-source.zip').write_bytes(b'broken archive')
    report = StorageMaintenance(home).inventory()
    assert report['protected_backups'] == [valid.name]
    assert not any(row['eligible'] for row in report['candidates'])


def test_log_rotation_is_capped_in_every_live_service():
    root = Path(__file__).resolve().parents[1]
    for filename in ('compose.aws.free.yaml', 'compose.production.yaml'):
        config = yaml.safe_load((root / filename).read_text())
        for service in config['services'].values():
            assert service['logging'] == {'driver': 'json-file', 'options': {'max-size': '10m', 'max-file': '3'}}
