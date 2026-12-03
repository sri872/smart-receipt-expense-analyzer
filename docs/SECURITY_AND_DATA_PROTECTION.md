# Security and Data Protection

## Current storage model

The application runs locally and binds to loopback by default. It stores receipt records in SQLite and original receipt files in the local uploads directory. New database and upload files are restricted to the current OS user on POSIX systems. Existing or custom data directories are not automatically permission-normalized by application startup; protect those paths before use. The existing local data tree for this release was copied and SHA-256 checked before its file and directory modes were restricted to owner-only. The account password is stored as a salted scrypt hash, with persistent sign-in throttling and a 30-minute idle timeout.

**The live SQLite database and receipt images are not encrypted by the application.** File permissions do not equal encryption. On macOS, enable FileVault to protect the device volume while it is powered off. This is an operating-system safeguard, not application-level database encryption.

## Encrypted downloadable backups

New `.srb` downloads use AES-256-GCM authenticated encryption. A random 128-bit salt and 96-bit nonce are generated for each backup. The encryption key is derived from the user-entered passphrase using scrypt (`N=32768`, `r=8`, `p=1`). The versioned envelope header is authenticated as associated data. Archive members are separately checked with SHA-256 and the SQLite snapshot is checked for database integrity and foreign-key violations before restore.

The passphrase is never written to the database, backup, or a configuration file. It remains in the active Streamlit session while its widget is open. Use a unique passphrase and store it in a password manager. **There is no password reset or recovery service. If the passphrase is lost, the encrypted backup cannot be opened.** Keep the passphrase and the backup in separate protected locations.

To rotate a backup passphrase, open the existing `.srb` with its current passphrase and create a new encrypted copy with a new passphrase. Keep the old backup until the new file has been downloaded and verified. Rotation re-encrypts a backup; it does not change the active database or old backup files.

Legacy `.zip` backups are plaintext. The app retains compatibility for local recovery but labels them and requires explicit acknowledgement before preview/restore. Recreate them as `.srb` if they need to be retained or transferred.

The automatic pre-model-promotion recovery point and the separate full-backup compatibility API also create plaintext ZIP files. They are stored as local recovery artifacts and are not encrypted by the backup passphrase flow. On POSIX systems newly created archives are owner-readable only; protect these files and the device with OS-level controls, and do not transfer them as confidential backups.

## Database encryption status

SQLCipher is not wired into the current Python/SQLite connection layer. Standard `sqlite3` does not encrypt the database. The installed environment has neither `sqlcipher3` nor `pysqlcipher3`, and its SQLite library reports no SQLCipher cipher version. Zetetic's [Python integration guidance](https://www.zetetic.net/sqlcipher/sqlcipher-python/) says there is no turnkey Python solution and notes that its support does not extend to the Python package/binding boundary. The app therefore does not claim database encryption and does not convert an existing database automatically. An encrypted database migration remains deferred until a trusted SQLCipher Python distribution and key lifecycle are selected and tested on a copy. Any future migration must preserve the original file, create a separate encrypted database, validate schema/records/foreign keys and receipt references, verify decryption after restart, and provide rollback and key-recovery instructions before switching the app.

## Restore and archive safeguards

Restore validates the authenticated envelope (for `.srb`), archive member names and types, per-file and total sizes, compression ratio, checksums, SQLite integrity, and foreign keys before touching live files. Restore still requires a separate confirmation and retains a safety copy. The archive format is local recovery tooling; it is not a substitute for encrypted disk storage or an independently maintained off-device backup.
