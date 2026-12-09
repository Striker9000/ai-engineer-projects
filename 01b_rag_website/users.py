"""
users.py - the user list for the RAG website (a stand-in for company SSO).

    python users.py add <username> <role>     # prompts for a password (roles: staff, manager, admin)
    python users.py list
    python users.py seed-demo                 # makes 3 demo users with random passwords,
                                              # written to demo_passwords.txt (local only, never commit)

Passwords are never stored. We store a salted PBKDF2 hash, the same idea real systems use.
In a real company you'd skip this file entirely and use Microsoft Entra ID / Okta sign-in.
"""
import getpass
import hashlib
import hmac
import json
import secrets
import sys
from pathlib import Path

HERE = Path(__file__).parent
USERS = HERE / "users.json"
ROLES = {"staff", "manager", "admin"}


def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000).hex()


def load():
    return json.loads(USERS.read_text(encoding="utf-8")) if USERS.exists() else {}


def add(username, role, password):
    if role not in ROLES:
        raise SystemExit(f"role must be one of {ROLES}")
    users = load()
    salt = secrets.token_hex(16)
    users[username] = {"role": role, "salt": salt, "hash": _hash(password, salt)}
    USERS.write_text(json.dumps(users, indent=2), encoding="utf-8")


def check(username, password):
    """Returns the user's role if the password is right, else None."""
    u = load().get(username)
    if u and hmac.compare_digest(u["hash"], _hash(password, u["salt"])):
        return u["role"]
    return None


if __name__ == "__main__":
    cmd = sys.argv[1:] or ["list"]
    if cmd[0] == "add" and len(cmd) == 3:
        pw = getpass.getpass(f"Password for {cmd[1]}: ")
        add(cmd[1], cmd[2], pw)
        print(f"added {cmd[1]} ({cmd[2]})")
    elif cmd[0] == "seed-demo":
        lines = []
        for name, role in [("ty", "admin"), ("maria", "manager"), ("intern", "staff")]:
            pw = secrets.token_urlsafe(9)
            add(name, role, pw)
            lines.append(f"{name:<8} {role:<8} {pw}")
        (HERE / "demo_passwords.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("3 demo users created. Passwords are in demo_passwords.txt")
    else:
        for name, u in load().items():
            print(f"{name:<12} {u['role']}")
