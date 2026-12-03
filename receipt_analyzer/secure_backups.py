"""Authenticated encryption envelope for downloadable application backups."""
from __future__ import annotations

import hashlib
import os

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


MAGIC = b"SRAE\x01"
SALT_BYTES = 16
NONCE_BYTES = 12
TAG_BYTES = 16
KEY_BYTES = 32
SCRYPT_N = 2**15
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_MAXMEM = 64 * 1024 * 1024
MAX_BACKUP_BYTES = 256 * 1024 * 1024
HEADER_BYTES = len(MAGIC) + SALT_BYTES + NONCE_BYTES


def _derive_key(passphrase: str, salt: bytes) -> bytes:
    if not isinstance(passphrase, str) or len(passphrase) < 12:
        raise ValueError("Use a backup passphrase with at least 12 characters.")
    passphrase_bytes = passphrase.encode("utf-8")
    if len(passphrase_bytes) > 1024:
        raise ValueError("Backup passphrase is too long.")
    try:
        return hashlib.scrypt(
            passphrase_bytes,
            salt=salt,
            n=SCRYPT_N,
            r=SCRYPT_R,
            p=SCRYPT_P,
            maxmem=SCRYPT_MAXMEM,
            dklen=KEY_BYTES,
        )
    except (ValueError, MemoryError) as exc:
        raise ValueError("Could not derive the backup encryption key safely.") from exc


def encrypt_backup(plaintext: bytes, passphrase: str) -> bytes:
    """Encrypt a validated ZIP backup with AES-256-GCM and scrypt key derivation."""
    if not isinstance(plaintext, bytes) or not plaintext:
        raise ValueError("Backup content is empty or invalid.")
    if len(plaintext) > MAX_BACKUP_BYTES:
        raise ValueError("Backup content exceeds the encrypted-backup size limit.")
    salt = os.urandom(SALT_BYTES)
    nonce = os.urandom(NONCE_BYTES)
    header = MAGIC + salt + nonce
    key = _derive_key(passphrase, salt)
    return header + AESGCM(key).encrypt(nonce, plaintext, header)


def decrypt_backup(envelope: bytes, passphrase: str) -> bytes:
    """Authenticate and decrypt an application backup without writing plaintext."""
    if not isinstance(envelope, bytes) or len(envelope) < HEADER_BYTES + TAG_BYTES:
        raise ValueError("Encrypted backup is truncated or invalid.")
    if len(envelope) > MAX_BACKUP_BYTES + HEADER_BYTES + TAG_BYTES:
        raise ValueError("Encrypted backup exceeds the size limit.")
    if not envelope.startswith(MAGIC):
        raise ValueError("File is not a supported encrypted Smart Receipt backup.")
    header = envelope[:HEADER_BYTES]
    salt = envelope[len(MAGIC):len(MAGIC) + SALT_BYTES]
    nonce = envelope[len(MAGIC) + SALT_BYTES:HEADER_BYTES]
    key = _derive_key(passphrase, salt)
    try:
        plaintext = AESGCM(key).decrypt(nonce, envelope[HEADER_BYTES:], header)
    except InvalidTag as exc:
        raise ValueError("Backup could not be authenticated. Check the passphrase and file integrity.") from exc
    if not plaintext or len(plaintext) > MAX_BACKUP_BYTES:
        raise ValueError("Decrypted backup is empty or exceeds the size limit.")
    return plaintext


def reencrypt_backup(envelope: bytes, old_passphrase: str, new_passphrase: str) -> bytes:
    """Rotate a backup passphrase without restoring or changing live records."""
    return encrypt_backup(decrypt_backup(envelope, old_passphrase), new_passphrase)
