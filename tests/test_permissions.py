import os
import stat

import pytest

from omi_alterego.db import Database

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")


def mode(path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


async def test_new_database_is_private_even_with_a_permissive_umask(tmp_path):
    old = os.umask(0o000)
    try:
        path = tmp_path / "newdir" / "ae.db"
        db = Database(str(path))
        await db.init()
        await db.set_meta("k", "v")  # forces WAL/SHM files to exist
    finally:
        os.umask(old)
    assert mode(path.parent) == 0o700
    assert mode(path) == 0o600
    for suffix in ("-wal", "-shm"):
        side = type(path)(str(path) + suffix)
        if side.exists():
            assert mode(side) == 0o600


async def test_existing_world_readable_database_is_tightened(tmp_path):
    path = tmp_path / "ae.db"
    path.write_bytes(b"")
    os.chmod(path, 0o644)
    await Database(str(path)).init()
    assert mode(path) == 0o600


async def test_existing_directory_is_not_chmodded(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    os.chmod(shared, 0o755)
    await Database(str(shared / "ae.db")).init()
    assert mode(shared) == 0o755
    assert mode(shared / "ae.db") == 0o600
