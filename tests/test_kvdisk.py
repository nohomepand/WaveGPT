import tempfile
import unittest
from pathlib import Path

from fourier_net.absprog.kvdisk import KVCache, KVPack


class KVDiskTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.disk_path = Path(self.tempdir.name) / "cache.db"

    def tearDown(self):
        self.tempdir.cleanup()

    def test_cache_set_get_and_memory_limit(self):
        cache = KVCache(self.disk_path, max_memory_cache_size_in_bytes=1)
        cache["answer"] = {"value": 42}
        cache["number"] = 7

        self.assertEqual(cache["answer"], {"value": 42})
        self.assertEqual(cache["number"], 7)
        cache.close()

    def test_flush_and_read_only_pack(self):
        cache = KVCache(self.disk_path)
        cache["name"] = "WaveGPT"
        cache[10] = ["ten", {"ok": True}]
        pack = cache.to_pack()

        self.assertIsInstance(pack, KVPack)
        self.assertEqual(cache.disk_path, self.disk_path)
        self.assertEqual(pack.disk_path, Path(str(self.disk_path) + ".pack"))
        self.assertTrue(pack.disk_path.exists())
        self.assertEqual(pack["name"], "WaveGPT")
        self.assertEqual(pack[10], ["ten", {"ok": True}])
        self.assertRaises(KeyError, lambda: pack["missing"])
        self.assertRaises(
            ValueError,
            lambda: pack.__setitem__("new", "value"),
        )

        pack.close()
        cache.close()

    def test_pack_to_cache_is_writable(self):
        cache = KVCache(self.disk_path)
        cache["key"] = "old"
        pack = cache.to_pack()

        reopened = pack.to_cache()
        reopened["key"] = "new"
        reopened["other"] = 123

        updated = reopened.to_pack()
        self.assertEqual(updated["key"], "new")
        self.assertEqual(updated["other"], 123)
        updated.close()
        reopened.close()
        pack.close()
        cache.close()

    def test_key_value_item_generators(self):
        cache = KVCache(self.disk_path)
        cache["first"] = 1
        cache[(2, "tuple")] = {"two": 2}
        cache["disk"] = 3

        self.assertEqual(
            set(cache.keys()),
            {"first", (2, "tuple"), "disk"},
        )
        self.assertEqual(len(list(cache.values())), 3)
        self.assertEqual(dict(cache.items())["disk"], 3)

        pack = cache.to_pack()
        keys = list(pack.keys())
        values = list(pack.values())
        items = list(pack.items())

        self.assertEqual(set(keys), {"first", (2, "tuple"), "disk"})
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(len(values), 3)
        self.assertEqual(dict(items)["first"], 1)
        self.assertEqual(dict(items)[(2, "tuple")], {"two": 2})
        self.assertEqual(dict(items)["disk"], 3)

        pack.close()
        cache.close()

    def test_many_items(self):
        n = 1000
        cache = KVCache(self.disk_path)
        for i in range(n):
            cache[i] = f"i={i}"
        pack = cache.to_pack()
        self.assertEqual(len(pack), n)
        
        for k, v in pack.items():
            print(k, v)
        
        pack.close()
        cache.close()

    def test_close_is_idempotent_and_context_managed(self):
        with KVCache(self.disk_path) as cache:
            cache["key"] = "value"
            pack = cache.to_pack()
            pack.close()

        cache.close()

    def test_delete_from_cache_and_pack_is_read_only(self):
        cache = KVCache(self.disk_path, max_memory_cache_size_in_bytes=1)
        cache["disk"] = "value"
        cache["memory"] = "other"

        del cache["memory"]
        self.assertRaises(KeyError, lambda: cache["memory"])

        del cache["disk"]
        self.assertRaises(KeyError, lambda: cache["disk"])

        cache["kept"] = 123
        pack = cache.to_pack()
        self.assertEqual(dict(pack.items()), {"kept": 123})
        self.assertRaises(ValueError, lambda: pack.__delitem__("kept"))
        pack.close()
        cache.close()
        


if __name__ == "__main__":
    unittest.main()
