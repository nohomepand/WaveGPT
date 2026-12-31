import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from fourier_net.tokenizers.image import (
    ImageConvPatchifyEncoder,
    ImageDCT2Encoder,
)


class ImageTokenizerTests(unittest.TestCase):
    def make_image(self) -> Image.Image:
        rng = np.random.default_rng(123)
        array = rng.integers(0, 256, size=(13, 11, 3), dtype=np.uint8)
        return Image.fromarray(array, mode="RGB")

    def test_pillow_roundtrip_with_half_patch_stride(self) -> None:
        image = self.make_image()
        with tempfile.TemporaryDirectory() as td:
            encoder = ImageDCT2Encoder(
                patch_size=8,
                stride=4,
                levels=256,
                keep_ratio=1.0,
                device="cpu",
                cache_dir=Path(td) / "cache",
            )
            try:
                encoder.fit(image)
                ids = encoder.encode(image)
                # Padded grid is 16x12; starts every 4 pixels give
                # 3 x 2 patches, each with 3 x 8 x 8 coefficients.
                self.assertEqual(ids.shape, (3 * 2 * 3 * 8 * 8,))

                decoder = encoder.getDecoder()
                decoded = decoder.decode_pil(ids)
                self.assertEqual(decoded.mode, "RGB")
                self.assertEqual(decoded.size, image.size)

                original = np.asarray(image, dtype=np.float64) / 255.0
                restored = decoder.decode(ids)
                self.assertEqual(restored.shape, original.shape)
                self.assertLess(np.mean(np.abs(restored - original)), 0.02)

                bundle = Path(td) / "image.bundle"
                encoder.save(bundle)
                loaded = type(decoder).load(bundle, device="cpu")
                self.assertEqual(loaded.decode_pil(ids).size, image.size)
            finally:
                encoder.close()

    def test_encode_file_and_bytes(self) -> None:
        image = self.make_image()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sample.png"
            image.save(path)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")

            encoder = ImageDCT2Encoder(
                patch_size=8,
                stride=4,
                device="cpu",
                cache_dir=Path(td) / "cache",
            )
            try:
                encoder.fit(path)
                from_file = encoder.encode_file(path)
                from_bytes = encoder.encode_bytes(buffer.getvalue())
                np.testing.assert_array_equal(from_file, from_bytes)

                output = Path(td) / "decoded.png"
                encoder.getDecoder().save_image(from_file, output)
                with Image.open(output) as decoded:
                    self.assertEqual(decoded.size, image.size)
                    self.assertEqual(decoded.mode, "RGB")
            finally:
                encoder.close()

    def test_non_overlapping_stride_remains_available(self) -> None:
        image = Image.fromarray(
            np.zeros((16, 16, 3), dtype=np.uint8), mode="RGB"
        )
        with tempfile.TemporaryDirectory() as td:
            encoder = ImageDCT2Encoder(
                patch_size=8,
                device="cpu",
                cache_dir=Path(td) / "cache",
            )
            try:
                self.assertEqual(encoder.stride, 8)
                encoder.fit(image)
                ids = encoder.encode(image)
                self.assertEqual(ids.shape, (2 * 2 * 3 * 8 * 8,))
                self.assertEqual(
                    encoder.getDecoder().decode_pil(ids).size, (16, 16)
                )
            finally:
                encoder.close()


class ConvPatchifyImageTokenizerTests(unittest.TestCase):
    def make_image(self) -> Image.Image:
        y, x = np.mgrid[0:32, 0:24]
        array = np.stack(
            [
                x / 23.0,
                y / 31.0,
                ((x - 12) ** 2 + (y - 16) ** 2 < 64).astype(np.float64),
            ],
            axis=-1,
        )
        return Image.fromarray(np.rint(array * 255).astype(np.uint8), mode="RGB")

    def test_one_token_per_cell_and_pillow_roundtrip(self) -> None:
        image = self.make_image()
        encoder = ImageConvPatchifyEncoder(
            patch_size=8,
            stride=4,
            latent_dim=16,
            vocab_size=64,
            kmeans_iterations=10,
        )
        encoder.fit(image)

        vectors = encoder.encode_vectors(image)
        ids = encoder.encode(image)
        # 32x24 with an 8-pixel receptive field every 4 pixels is a
        # 7x5 cell grid, hence exactly 35 discrete tokens.
        self.assertEqual(vectors.shape, (7, 5, 16))
        self.assertEqual(ids.shape, (35,))
        self.assertGreaterEqual(ids.min(), 0)
        self.assertLess(ids.max(), encoder.vocab_size)

        decoder = encoder.getDecoder()
        decoded = decoder.decode_pil(ids)
        self.assertEqual(decoded.mode, "RGB")
        self.assertEqual(decoded.size, image.size)
        original = np.asarray(image, dtype=np.float64) / 255.0
        self.assertLess(np.mean(np.abs(decoder.decode(ids) - original)), 0.08)

        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / "patchify.bundle"
            encoder.save(bundle)
            loaded = type(decoder).load(bundle)
            self.assertEqual(loaded.decode_pil(ids).size, image.size)

    def test_encode_file_and_bytes(self) -> None:
        image = self.make_image()
        encoder = ImageConvPatchifyEncoder(
            patch_size=8,
            latent_dim=8,
            vocab_size=32,
            kmeans_iterations=5,
        )
        encoder.fit(image)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sample.png"
            image.save(path)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            np.testing.assert_array_equal(
                encoder.encode_file(path),
                encoder.encode_bytes(buffer.getvalue()),
            )


if __name__ == "__main__":
    unittest.main()
