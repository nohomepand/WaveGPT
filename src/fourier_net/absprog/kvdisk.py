
from __future__ import annotations

import pathlib
import pickle
import sqlite3
from collections import OrderedDict

import msgpack
import numba

_PICKLE_PREFIX = b"WF_PICKLE:"


@numba.njit(cache=True)
def _entry_size(key_size: int, value_size: int) -> int:
    return key_size + value_size


@numba.njit(cache=True)
def _unique_count(disk_count: int, memory_count: int, overlap_count: int) -> int:
    return disk_count + memory_count - overlap_count


@numba.njit(cache=True)
def _should_flush_batch(pending_count: int, batch_size: int) -> bool:
    return pending_count >= batch_size


def _pack_path(cache_path: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(str(cache_path) + ".pack")


def _cache_path(pack_path: pathlib.Path) -> pathlib.Path:
    if pack_path.name.endswith(".pack"):
        return pathlib.Path(str(pack_path)[:-len(".pack")])
    return pack_path

def _encode_key(key: object) -> bytes:
    if isinstance(key, str):
        envelope = ("str", key)
    elif isinstance(key, bool):
        envelope = ("bool", key)
    elif isinstance(key, int):
        envelope = ("int", key)
    elif isinstance(key, float):
        envelope = ("float", key)
    elif isinstance(key, bytes):
        envelope = ("bytes", key)
    elif isinstance(key, tuple):
        return _PICKLE_PREFIX + pickle.dumps(key, protocol=5)
    elif key is None:
        envelope = ("none", None)
    else:
        try:
            hash(key)
        except TypeError as exc:
            raise TypeError("Key must be hashable") from exc
        envelope = ("object", key)

    try:
        return msgpack.packb(envelope, use_bin_type=True)
    except (TypeError, ValueError, OverflowError):
        try:
            return _PICKLE_PREFIX + pickle.dumps(key, protocol=5)
        except (pickle.PickleError, AttributeError, TypeError) as exc:
            raise TypeError("Key cannot be serialized") from exc

def _encode_value(value: object) -> bytes:
    try:
        return msgpack.packb(value, use_bin_type=True)
    except (TypeError, ValueError, OverflowError):
        try:
            return _PICKLE_PREFIX + pickle.dumps(value, protocol=5)
        except (pickle.PickleError, AttributeError, TypeError) as exc:
            raise TypeError("Value cannot be serialized") from exc

def _decode_value(payload: bytes) -> object:
    if payload.startswith(_PICKLE_PREFIX):
        return pickle.loads(payload[len(_PICKLE_PREFIX):])
    return msgpack.unpackb(payload, raw=False)

def _decode_key(payload: bytes) -> object:
    if payload.startswith(_PICKLE_PREFIX):
        return pickle.loads(payload[len(_PICKLE_PREFIX):])

    kind, key = msgpack.unpackb(payload, raw=False)
    if kind == "tuple":
        return tuple(key)
    return key


def _open_database(path: pathlib.Path) -> sqlite3.Connection:
    connection = sqlite3.connect(str(path))
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA busy_timeout=5000")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS kv "
        "(key BLOB PRIMARY KEY, value BLOB NOT NULL)"
    )
    connection.commit()
    return connection


class KVCache:
    """
    ディスクにKey-Valueペアを保存するオンラインキャッシュ。

    メモリ上では設定バイト数以下のLRUキャッシュを保持し、
    あふれたエントリをSQLiteのB-treeインデックスへ書き出す。
    各キーと値はmsgpackでシリアライズされる。
    """
    __disk_path: pathlib.Path
    __max_memory_cache_size_in_bytes: int
    __memory: OrderedDict[bytes, tuple[int, object]]

    def __init__(
        self,
        disk_path: str | pathlib.Path,
        max_memory_cache_size_in_bytes: int = 1024 * 1024,
    ) -> None:
        self.__disk_path = pathlib.Path(disk_path)
        self.__disk_path.parent.mkdir(parents=True, exist_ok=True)
        if not isinstance(max_memory_cache_size_in_bytes, int):
            raise TypeError("max_memory_cache_size_in_bytes must be an integer")
        self.__max_memory_cache_size_in_bytes = max(
            max_memory_cache_size_in_bytes, 1
        )
        self.__memory = OrderedDict()
        self.__memory_size = 0
        self.__pending_disk_rows: dict[bytes, bytes] = {}
        self.__disk_connection = _open_database(self.__disk_path)
        self.__closed = False

    @property
    def disk_path(self) -> pathlib.Path:
        return self.__disk_path

    @property
    def max_memory_cache_size_in_bytes(self) -> int:
        return self.__max_memory_cache_size_in_bytes

    def __setitem__(self, key: object, value: object) -> None:
        if self.__closed:
            raise ValueError("KVCache is closed")
        hash(key)
        key_blob = _encode_key(key)
        value_blob = _encode_value(value)

        if key_blob in self.__memory:
            old_size, _ = self.__memory.pop(key_blob)
            self.__memory_size -= old_size

        entry_size = _entry_size(len(key_blob), len(value_blob))
        self.__memory[key_blob] = (entry_size, value)
        self.__memory_size += entry_size
        self.__evict_over_capacity()

    def __getitem__(self, key: object) -> object:
        if self.__closed:
            raise ValueError("KVCache is closed")
        hash(key)
        key_blob = _encode_key(key)

        if key_blob in self.__memory:
            entry_size, value = self.__memory.pop(key_blob)
            self.__memory[key_blob] = (entry_size, value)
            return value

        pending_value = self.__pending_disk_rows.get(key_blob)
        if pending_value is not None:
            value = _decode_value(pending_value)
            entry_size = _entry_size(len(key_blob), len(pending_value))
            self.__memory[key_blob] = (entry_size, value)
            self.__memory_size += entry_size
            self.__evict_over_capacity()
            return value

        row = self.__disk_connection.execute(
            "SELECT value FROM kv WHERE key = ?", (key_blob,)
        ).fetchone()
        if row is None:
            raise KeyError(key)

        value = _decode_value(row[0])
        entry_size = _entry_size(len(key_blob), len(row[0]))
        self.__memory[key_blob] = (entry_size, value)
        self.__memory_size += entry_size
        self.__evict_over_capacity()
        return value

    def __delitem__(self, key: object) -> None:
        if self.__closed:
            raise ValueError("KVCache is closed")
        hash(key)
        key_blob = _encode_key(key)

        found = False
        if key_blob in self.__memory:
            entry_size, _ = self.__memory.pop(key_blob)
            self.__memory_size -= entry_size
            found = True

        if key_blob in self.__pending_disk_rows:
            del self.__pending_disk_rows[key_blob]
            found = True

        cursor = self.__disk_connection.execute(
            "DELETE FROM kv WHERE key = ?", (key_blob,)
        )
        if cursor.rowcount > 0:
            found = True
            self.__disk_connection.commit()

        if not found:
            raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        try:
            self[key]
        except (KeyError, TypeError):
            return False
        return True

    def __len__(self) -> int:
        if self.__closed:
            raise ValueError("KVCache is closed")
        row = self.__disk_connection.execute(
            "SELECT COUNT(*) FROM kv"
        ).fetchone()
        disk_count = int(row[0])
        memory_keys = set(self.__memory)
        pending_keys = set(self.__pending_disk_rows)
        all_memory_keys = memory_keys | pending_keys
        memory_count = len(all_memory_keys)
        overlap_count = 0
        for key_blob in all_memory_keys:
            disk_row = self.__disk_connection.execute(
                "SELECT 1 FROM kv WHERE key = ?", (key_blob,)
            ).fetchone()
            if disk_row is not None:
                overlap_count += 1
        return _unique_count(disk_count, memory_count, overlap_count)

    def keys(self):
        yielded = set()

        for key_blob, in self.__disk_connection.execute("SELECT key FROM kv"):
            yielded.add(key_blob)
            yield _decode_key(key_blob)

        for key_blob in tuple(self.__memory):
            if key_blob not in yielded:
                yielded.add(key_blob)
                yield _decode_key(key_blob)

        for key_blob in tuple(self.__pending_disk_rows):
            if key_blob not in yielded:
                yielded.add(key_blob)
                yield _decode_key(key_blob)

    def values(self):
        for key in self.keys():
            yield self[key]

    def items(self):
        for key in self.keys():
            yield key, self[key]

    def __evict_over_capacity(self) -> None:
        while self.__memory_size > self.__max_memory_cache_size_in_bytes:
            key_blob, (entry_size, value) = self.__memory.popitem(last=False)
            self.__memory_size -= entry_size
            value_blob = _encode_value(value)
            self.__pending_disk_rows[key_blob] = value_blob

        if _should_flush_batch(len(self.__pending_disk_rows), 1024):
            self.__disk_connection.executemany(
                "INSERT OR REPLACE INTO kv(key, value) VALUES (?, ?)",
                tuple(self.__pending_disk_rows.items()),
            )
            self.__pending_disk_rows.clear()

    def flush_pack(self) -> None:
        if self.__closed:
            raise ValueError("KVCache is closed")

        self.__disk_connection.commit()

        if self.__pending_disk_rows:
            self.__disk_connection.executemany(
                "INSERT OR REPLACE INTO kv(key, value) VALUES (?, ?)",
                tuple(self.__pending_disk_rows.items()),
            )
            self.__pending_disk_rows.clear()

        memory_rows = [
            (key_blob, _encode_value(value))
            for key_blob, (_, value) in self.__memory.items()
        ]
        if memory_rows:
            self.__disk_connection.executemany(
                "INSERT OR REPLACE INTO kv(key, value) VALUES (?, ?)",
                memory_rows,
            )
            self.__disk_connection.commit()

        pack_path = _pack_path(self.__disk_path)
        pack_path.parent.mkdir(parents=True, exist_ok=True)
        pack_connection = _open_database(pack_path)
        try:
            pack_connection.execute("DELETE FROM kv")
            pack_connection.executemany(
                "INSERT INTO kv(key, value) VALUES (?, ?)",
                self.__disk_connection.execute("SELECT key, value FROM kv"),
            )
            pack_connection.commit()
        finally:
            pack_connection.close()

    def close(self) -> None:
        if self.__closed:
            return
        if self.__pending_disk_rows:
            self.__disk_connection.executemany(
                "INSERT OR REPLACE INTO kv(key, value) VALUES (?, ?)",
                tuple(self.__pending_disk_rows.items()),
            )
            self.__pending_disk_rows.clear()
        self.__disk_connection.commit()
        self.__disk_connection.execute("PRAGMA wal_checkpoint(PASSIVE)")
        self.__disk_connection.close()
        self.__closed = True

    def __enter__(self) -> KVCache:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def to_pack(self, on_memory_LRU_size_in_count: int = 1024) -> KVPack:
        self.flush_pack()
        return KVPack(
            _pack_path(self.__disk_path),
            on_memory_LRU_size_in_count=on_memory_LRU_size_in_count,
        )


class KVPack:
    """
    KVCache#flush_pack()が生成したSQLite/msgpack形式の読み取り専用キャッシュ。

    ディスク上のB-treeインデックスからキーを検索し、最近使用した
    エントリだけを指定個数までメモリ上のLRUとして保持する。
    """
    __disk_path: pathlib.Path
    __on_memory_LRU_size_in_count: int

    def __init__(
        self,
        disk_path: str | pathlib.Path,
        on_memory_LRU_size_in_count: int = 1024,
    ) -> None:
        self.__disk_path = pathlib.Path(disk_path)
        if not isinstance(on_memory_LRU_size_in_count, int):
            raise TypeError("on_memory_LRU_size_in_count must be an integer")
        self.__on_memory_LRU_size_in_count = max(
            on_memory_LRU_size_in_count, 1
        )
        if not self.disk_path.exists():
            raise ValueError(f"{self.disk_path} does not exist")

        uri = self.disk_path.resolve().as_uri() + "?mode=ro"
        self.__disk_connection = sqlite3.connect(uri, uri=True)
        self.__disk_connection.execute("PRAGMA query_only=ON")
        self.__disk_connection.execute("PRAGMA busy_timeout=5000")
        try:
            self.__disk_connection.execute(
                "SELECT key, value FROM kv LIMIT 1"
            ).fetchone()
        except sqlite3.DatabaseError as exc:
            self.__disk_connection.close()
            raise ValueError(f"{self.disk_path} is not a KV pack") from exc

        self.__memory: OrderedDict[bytes, object] = OrderedDict()
        self.__closed = False

    @property
    def disk_path(self) -> pathlib.Path:
        return self.__disk_path

    @property
    def on_memory_LRU_size_in_count(self) -> int:
        return self.__on_memory_LRU_size_in_count

    def to_cache(self, max_memory_cache_size_in_bytes: int = 1024 * 1024) -> KVCache:
        cache_path = _cache_path(self.__disk_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_connection = _open_database(cache_path)
        try:
            cache_connection.execute("DELETE FROM kv")
            cache_connection.executemany(
                "INSERT INTO kv(key, value) VALUES (?, ?)",
                self.__disk_connection.execute("SELECT key, value FROM kv"),
            )
            cache_connection.commit()
        finally:
            cache_connection.close()
        self.close()
        return KVCache(cache_path, max_memory_cache_size_in_bytes=max_memory_cache_size_in_bytes)

    def __setitem__(self, key: object, value: object) -> None:
        if self.__closed:
            raise ValueError("KVPack is closed")
        raise ValueError("Cannot insert/modify Key-Value pair")

    def __delitem__(self, key: object) -> None:
        if self.__closed:
            raise ValueError("KVPack is closed")
        raise ValueError("Cannot delete Key-Value pair")

    def __getitem__(self, key: object) -> object:
        if self.__closed:
            raise ValueError("KVPack is closed")
        hash(key)
        key_blob = _encode_key(key)

        if key_blob in self.__memory:
            value = self.__memory.pop(key_blob)
            self.__memory[key_blob] = value
            return value

        row = self.__disk_connection.execute(
            "SELECT value FROM kv WHERE key = ?", (key_blob,)
        ).fetchone()
        if row is None:
            raise KeyError(key)

        value = _decode_value(row[0])
        self.__memory[key_blob] = value
        while len(self.__memory) > self.__on_memory_LRU_size_in_count:
            self.__memory.popitem(last=False)
        return value

    def __contains__(self, key: object) -> bool:
        try:
            self[key]
        except (KeyError, TypeError):
            return False
        return True

    def __len__(self) -> int:
        if self.__closed:
            raise ValueError("KVPack is closed")
        row = self.__disk_connection.execute(
            "SELECT COUNT(*) FROM kv"
        ).fetchone()
        return int(row[0])

    def keys(self):
        for (key_blob,) in self.__disk_connection.execute("SELECT key FROM kv"):
            yield _decode_key(key_blob)

    def values(self):
        for (value_blob,) in self.__disk_connection.execute("SELECT value FROM kv"):
            yield _decode_value(value_blob)

    def items(self):
        for (key_blob, value_blob) in self.__disk_connection.execute(
            "SELECT key, value FROM kv"
        ):
            yield _decode_key(key_blob), _decode_value(value_blob)

    def close(self) -> None:
        if self.__closed:
            return
        self.__disk_connection.close()
        self.__closed = True

    def __enter__(self) -> KVPack:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

