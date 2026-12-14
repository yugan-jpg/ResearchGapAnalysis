"""Create a Research+ demo account using the configured MongoDB database."""

import sys
from getpass import getpass
from pathlib import Path

from pymongo.errors import DuplicateKeyError, PyMongoError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.passwords import new_account, normalize_email
from app.db.mongodb import close_mongo_client, get_database


def main() -> None:
    try:
        email = normalize_email(input("Account email: "))
        password = getpass("Password (at least 15 characters): ")
        if password != getpass("Confirm password: "):
            raise ValueError("Passwords do not match.")
        get_database().auth_users.insert_one(new_account(email, password))
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    except DuplicateKeyError:
        raise SystemExit("An account already exists for that email.") from None
    except (PyMongoError, RuntimeError):
        raise SystemExit("Could not create the account. Check the configured database and write access.") from None
    finally:
        close_mongo_client()
    print("Research+ account created.")


if __name__ == "__main__":
    main()
