"""Change a local account password without exposing credentials in shell history."""
from __future__ import annotations

import argparse
import getpass
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.accounts import AccountStore


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env', override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['password'])
    parser.add_argument('--username', default='admin')
    parser.add_argument('--database', help='Account catalog path (defaults to APP_ACCOUNT_DB or data/accounts.sqlite3)')
    args = parser.parse_args()
    store = AccountStore(args.database)
    store.bootstrap_admin()
    password = getpass.getpass('New password: ')
    if len(password) < 12 or password.casefold() == args.username.casefold():
        parser.error('Use a password of at least 12 characters different from the username.')
    confirmation = getpass.getpass('Repeat new password: ')
    if password != confirmation:
        parser.error('Passwords do not match. No changes made.')
    try:
        user = store.set_password(args.username, password)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Password updated for {user['username']}.")


if __name__ == '__main__':
    main()
