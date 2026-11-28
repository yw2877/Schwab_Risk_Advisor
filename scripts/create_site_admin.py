import argparse
from getpass import getpass

from engine.site_accounts import SITE_ACCOUNTS, AccountInputError


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a new administrator for AI Market Advisor.")
    parser.add_argument("email")
    args = parser.parse_args()
    password = getpass("Password (at least 12 characters): ")
    if password != getpass("Confirm password: "):
        parser.exit(1, "Passwords do not match.\n")
    SITE_ACCOUNTS.initialize()
    try:
        SITE_ACCOUNTS.register(args.email, password, is_admin=True)
    except AccountInputError as exc:
        if str(exc) == "admin_unavailable":
            parser.exit(1, "An administrator already exists or that email is already registered.\n")
        parser.exit(1, "Use a valid, unregistered email and a 12 to 128 character password.\n")
    print("Administrator created.")


if __name__ == "__main__":
    main()
