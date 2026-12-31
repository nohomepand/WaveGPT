import contextlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import torch

from fourier_net import eval7
from fourier_net.tokenizers.text import TextEncoder


def make_corpus() -> str:
    topics = ["天気", "音楽", "料理", "旅行", "数学", "歴史"]
    places = ["公園", "図書館", "海辺", "山道", "市場", "学校"]
    sentences = []
    for i in range(160):
        topic = topics[i % len(topics)]
        place = places[(i * 5) % len(places)]
        sentences.append(
            f"ユーザー: {i}日目に{place}で{topic}について考えました。\n"
            f"アシスタント: {place}では新しい発見が{i % 17}個ありました。\n"
        )
    return "".join(sentences)


class Eval7RegressionTests(unittest.TestCase):
    def make_encoder(self, root: Path, name: str) -> TextEncoder:
        return TextEncoder(
            vocab_size=512,
            cache_dir=root / name,
            device="cpu",
        )

    def test_text_roundtrip_and_encode_does_not_grow_vocab(self) -> None:
        corpus = make_corpus()
        with tempfile.TemporaryDirectory() as td:
            encoder = self.make_encoder(Path(td), "encoder")
            try:
                encoder.fit(corpus)
                ids = encoder.encode(corpus)
                self.assertEqual(encoder.getDecoder().decode(ids), corpus)

                vocab_before = encoder.vocab_size
                unseen = "ユーザー: 龘と😀と<0x3A>を見ました。\n"
                unseen_ids = encoder.encode(unseen)
                self.assertEqual(encoder.vocab_size, vocab_before)
                self.assertTrue(all(int(i) < vocab_before for i in unseen_ids))
                self.assertEqual(
                    encoder.getDecoder().decode(unseen_ids),
                    unseen,
                )
            finally:
                encoder.close()

    def test_tokenizer_bundle_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            encoder = self.make_encoder(root, "encoder")
            try:
                encoder.fit(make_corpus())
                first = root / "first.bundle"
                second = root / "second.bundle"
                encoder.save(first)
                encoder.save(second)
                self.assertEqual(first.read_bytes(), second.read_bytes())
                with zipfile.ZipFile(first) as bundle:
                    self.assertTrue(bundle.infolist())
                    for info in bundle.infolist():
                        self.assertEqual(info.date_time, (1980, 1, 1, 0, 0, 0))
            finally:
                encoder.close()

    def test_load_or_fit_tokenizer_cache_hit_and_split_key(self) -> None:
        corpus = make_corpus()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_dir = root / "tokenizer-cache"

            first_encoder = self.make_encoder(root, "first")
            first, first_output = self._capture_load_or_fit(
                first_encoder, corpus, cache_dir, text_splits=1000
            )
            try:
                self.assertIn("キャッシュしました", first_output)
                first_ids = [int(i) for i in first.encode(corpus)]
            finally:
                first.close()

            second_encoder = self.make_encoder(root, "second")
            second, second_output = self._capture_load_or_fit(
                second_encoder, corpus, cache_dir, text_splits=1000
            )
            try:
                self.assertIn("キャッシュから復元しました", second_output)
                self.assertEqual(
                    [int(i) for i in second.encode(corpus)],
                    first_ids,
                )
            finally:
                second.close()

            # Changing the fit chunking is a different fit condition and
            # must not reuse the previous cache entry.
            third_encoder = self.make_encoder(root, "third")
            third, third_output = self._capture_load_or_fit(
                third_encoder, corpus, cache_dir, text_splits=500
            )
            try:
                self.assertNotIn("キャッシュから復元しました", third_output)
                self.assertEqual(len(list(cache_dir.glob("*.tokenizer"))), 2)
            finally:
                third.close()

    def _capture_load_or_fit(self, encoder, corpus, cache_dir, *, text_splits):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            tokenizer = eval7.load_or_fit_tokenizer(
                encoder=encoder,
                text=corpus,
                cache_dir=cache_dir,
                text_splits=text_splits,
            )
        return tokenizer, output.getvalue()

    def test_complete_accepts_array_ids_and_unseen_prompt(self) -> None:
        torch.manual_seed(1234)
        with tempfile.TemporaryDirectory() as td:
            encoder = self.make_encoder(Path(td), "encoder")
            try:
                encoder.fit(make_corpus())
                vocab_before = encoder.vocab_size
                model = eval7.SpectralCompressedLM(
                    vocab_size=encoder.vocab_size,
                    embed_dim=32,
                    compression_ratio=0.5,
                    num_layers=2,
                    max_len=64,
                )
                answer = eval7.complete(
                    model,
                    encoder,
                    "ユーザー: 龘と😀について教えてください。\nアシスタント:",
                    torch.device("cpu"),
                    max_new_tokens=4,
                )
                self.assertIsInstance(answer, str)
                self.assertEqual(encoder.vocab_size, vocab_before)
            finally:
                encoder.close()


if __name__ == "__main__":
    unittest.main()
