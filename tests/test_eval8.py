import tempfile
import unittest
from pathlib import Path

import torch

from fourier_net import eval8
from fourier_net.tokenizers.text import TextEncoder


class Eval8Tests(unittest.TestCase):
    def make_model(self, attention_every: int) -> eval8.SpectralLMV2:
        torch.manual_seed(1234)
        model = eval8.SpectralLMV2(
            vocab_size=128,
            embed_dim=32,
            num_layers=4,
            max_len=64,
            attention_every=attention_every,
            attention_window=8,
        )
        model.eval()
        return model

    def test_forward_is_causal(self) -> None:
        for attention_every in (0, 2):
            with self.subTest(attention_every=attention_every):
                model = self.make_model(attention_every)
                tokens = torch.randint(0, 128, (2, 24))
                changed = tokens.clone()
                changed[:, 16:] = torch.randint(0, 128, (2, 8))
                with torch.no_grad():
                    original = model(tokens)
                    modified = model(changed)
                torch.testing.assert_close(
                    original[:, :16],
                    modified[:, :16],
                    rtol=1e-5,
                    atol=1e-5,
                )

    def test_recurrent_step_matches_forward(self) -> None:
        for attention_every in (0, 2):
            with self.subTest(attention_every=attention_every):
                model = self.make_model(attention_every)
                tokens = torch.randint(0, 128, (2, 20))
                with torch.no_grad():
                    expected = model(tokens)
                    states = model.init_states(2, torch.device("cpu"))
                    step_logits = []
                    for position in range(tokens.shape[1]):
                        logits, states = model.step_recurrent(
                            tokens[:, position], position, states
                        )
                        step_logits.append(logits)
                    actual = torch.stack(step_logits, dim=1)
                torch.testing.assert_close(
                    actual,
                    expected,
                    rtol=1e-5,
                    atol=1e-5,
                )

    def test_train_model_runs_one_epoch(self) -> None:
        torch.manual_seed(7)
        model = eval8.SpectralLMV2(
            vocab_size=64,
            embed_dim=32,
            num_layers=2,
            max_len=64,
            attention_every=0,
        )
        data = torch.randint(0, 64, (4096,))
        history = eval8.train_model(
            model,
            data[:3600],
            data[3600:],
            torch.device("cpu"),
            epochs=1,
            seq_len=32,
            batch_size=8,
            learning_rate=1e-3,
        )
        self.assertEqual(len(history), 1)
        self.assertTrue(torch.isfinite(torch.tensor(history[0]["train_loss"])))
        self.assertTrue(
            torch.isfinite(torch.tensor(history[0]["validation_loss"]))
        )

    def test_complete_with_unseen_prompt(self) -> None:
        corpus = (
            "ユーザー: 今日は良い天気ですね。\n"
            "アシスタント: はい、散歩に適した一日です。\n"
        ) * 80
        with tempfile.TemporaryDirectory() as td:
            tokenizer = TextEncoder(
                vocab_size=512,
                cache_dir=Path(td) / "tokenizer",
                device="cpu",
            )
            try:
                tokenizer.fit(corpus)
                vocab_before = tokenizer.vocab_size
                model = eval8.SpectralLMV2(
                    vocab_size=tokenizer.vocab_size,
                    embed_dim=32,
                    num_layers=2,
                    max_len=64,
                    attention_every=0,
                )
                answer = eval8.complete(
                    model,
                    tokenizer,
                    "ユーザー: 龘と😀について教えてください。\nアシスタント:",
                    torch.device("cpu"),
                    max_new_tokens=4,
                )
                self.assertIsInstance(answer, str)
                self.assertEqual(tokenizer.vocab_size, vocab_before)
            finally:
                tokenizer.close()


if __name__ == "__main__":
    unittest.main()
