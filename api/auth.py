"""
API key authentication for SoilHydraPredict.

Keys are stored as SHA-256 hashes in a JSON file (default: api_keys.json
at the repo root). This avoids keeping plaintext keys on disk.

Usage:
    # Generate a key (prints the plaintext once; stores the hash)
    python -m api.auth generate --label "alice@lab" --scope predict

    # List keys (shows labels + hashes, never plaintext)
    python -m api.auth list

    # Revoke a key
    python -m api.auth revoke --hash <first-16-of-hash>

Environment:
    SOILHYDRA_API_KEYS_FILE  — path to the keys file (default: api_keys.json)
    SOILHYDRA_API_KEY        — single key for quick dev use (bypasses file)
"""

import hashlib
import json
import os
import secrets
import sys
from datetime import datetime
from typing import Optional

from fastapi import Header, HTTPException, Request

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_KEYS_FILE = os.path.join(PROJECT_ROOT, "api_keys.json")


# ─────────────────────────────────────────────────────────────
# Key storage
# ─────────────────────────────────────────────────────────────
def _keys_file():
    return os.environ.get("SOILHYDRA_API_KEYS_FILE", DEFAULT_KEYS_FILE)


def _load_keys():
    path = _keys_file()
    if not os.path.exists(path):
        return {"keys": []}
    try:
        with open(path, "r") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {"keys": []}
        data.setdefault("keys", [])
        return data
    except Exception:
        return {"keys": []}


def _save_keys(data):
    path = _keys_file()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    # Best-effort chmod 600 so other users on the host can't read it
    try:
        os.chmod(path, 0o600)
    except Exception:
        pass


def _hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ─────────────────────────────────────────────────────────────
# Key lifecycle
# ─────────────────────────────────────────────────────────────
def create_key(label: str, scope: str = "predict", notes: str = "") -> dict:
    """
    Generate a new API key. Returns a dict with the plaintext key (shown
    once) and the stored entry. The plaintext is NOT saved anywhere.
    """
    raw = "shp_" + secrets.token_urlsafe(32)
    h = _hash_key(raw)
    entry = {
        "hash": h,
        "label": label,
        "scope": scope,
        "notes": notes,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "revoked": False,
    }
    data = _load_keys()
    data["keys"].append(entry)
    _save_keys(data)
    return {"plaintext": raw, "entry": entry}


def list_keys():
    """Return stored key entries (hashes only, never plaintext)."""
    return _load_keys().get("keys", [])


def revoke_key(hash_prefix: str) -> bool:
    """Mark a key as revoked by matching the first 16 hex chars of its hash."""
    data = _load_keys()
    changed = False
    for k in data["keys"]:
        if k["hash"].startswith(hash_prefix) and not k.get("revoked"):
            k["revoked"] = True
            changed = True
    if changed:
        _save_keys(data)
    return changed


# ─────────────────────────────────────────────────────────────
# Validation
# ─────────────────────────────────────────────────────────────
def validate_key(raw: str) -> Optional[dict]:
    """
    Return the key entry if `raw` is valid and not revoked, else None.
    """
    if not raw:
        return None
    h = _hash_key(raw)
    for k in list_keys():
        if k["hash"] == h and not k.get("revoked"):
            return k
    return None


# ─────────────────────────────────────────────────────────────
# FastAPI dependency
# ─────────────────────────────────────────────────────────────
def require_api_key(
    request: Request,
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None),
):
    """
    FastAPI dependency that enforces API key auth.

    Accepts either:
      - X-API-Key: shp_...
      - Authorization: Bearer shp_...

    Bypass for local dev:
      Set env SOILHYDRA_API_KEY=<raw> to accept a single hardcoded key.
    """
    # Dev bypass
    dev_key = os.environ.get("SOILHYDRA_API_KEY")
    if dev_key:
        raw = x_api_key or ""
        if authorization and authorization.lower().startswith("bearer "):
            raw = authorization[7:].strip()
        if raw == dev_key:
            return {"label": "dev-bypass", "scope": "all"}
        raise HTTPException(status_code=401, detail="Invalid API key.")

    # Normal path: extract from header
    raw = x_api_key
    if not raw and authorization and authorization.lower().startswith("bearer "):
        raw = authorization[7:].strip()

    if not raw:
        raise HTTPException(
            status_code=401,
            detail="Missing API key. Provide X-API-Key header or "
                   "Authorization: Bearer <key>.",
        )

    entry = validate_key(raw)
    if entry is None:
        raise HTTPException(status_code=401, detail="Invalid or revoked API key.")

    # Scope check: 'predict' = predict endpoints only;
    #              'admin' = everything including /versions, /manifest
    return entry


def require_admin_key(
    request: Request,
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None),
):
    """Like require_api_key but requires scope == 'admin' or dev bypass."""
    entry = require_api_key(request, x_api_key, authorization)
    if entry.get("scope") not in ("admin", "all"):
        raise HTTPException(
            status_code=403,
            detail="This endpoint requires an admin-scoped API key.",
        )
    return entry


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────
def _cli():
    import argparse

    parser = argparse.ArgumentParser(description="Manage SoilHydraPredict API keys.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    gen = sub.add_parser("generate", help="Generate a new API key")
    gen.add_argument("--label", required=True, help="Human label (e.g., email)")
    gen.add_argument("--scope", default="predict", choices=["predict", "admin"],
                     help="Key scope (default: predict)")
    gen.add_argument("--notes", default="", help="Free-text notes")

    sub.add_parser("list", help="List stored keys (hashes only)")

    rev = sub.add_parser("revoke", help="Revoke a key by hash prefix")
    rev.add_argument("--hash", required=True, help="First 16 chars of the hash")

    args = parser.parse_args()

    if args.cmd == "generate":
        result = create_key(args.label, args.scope, args.notes)
        print("API key generated. Copy the plaintext NOW — it won't be shown again.")
        print("")
        print(f"  Key:    {result['plaintext']}")
        print(f"  Hash:   {result['entry']['hash'][:16]}...")
        print(f"  Label:  {result['entry']['label']}")
        print(f"  Scope:  {result['entry']['scope']}")
        print(f"  Stored: {_keys_file()}")
    elif args.cmd == "list":
        keys = list_keys()
        if not keys:
            print("No keys stored.")
            return
        print(f"{'HASH':<18} {'LABEL':<24} {'SCOPE':<10} {'REVOKED':<8} CREATED")
        for k in keys:
            print(f"{k['hash'][:16]:<18} {k['label'][:23]:<24} "
                  f"{k['scope']:<10} {str(k.get('revoked', False)):<8} "
                  f"{k['created_at']}")
    elif args.cmd == "revoke":
        ok = revoke_key(args.hash)
        print("Revoked." if ok else "No matching key found (or already revoked).")


if __name__ == "__main__":
    _cli()