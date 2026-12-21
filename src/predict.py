"""Inference helper and CLI for single-character and segmented word recognition."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import BinaryIO

import joblib
import numpy as np
import torch
from PIL import Image

from src.config import MODELS_DIR
from src.model import build_char_model
from src.preprocess import preprocess_character_image, segment_word_characters


class CharacterPredictor:
    """Predict handwritten characters or multi-character words using trained CNN/ResNet-SE."""

    def __init__(self, model_dir: Path = MODELS_DIR) -> None:
        ckpt_path = model_dir / "best_cnn.pt"
        meta_path = model_dir / "metadata.joblib"
        if not ckpt_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Trained model not found in {model_dir}. Run `python -m src.train` first."
            )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        meta = joblib.load(meta_path)
        self.class_names: list[str] = meta["class_names"]

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.arch: str = ckpt.get("arch", meta.get("arch", "cnn"))
        self.model = build_char_model(arch=self.arch, num_classes=len(self.class_names)).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    def _infer_batch(self, arrays_28x28: list[np.ndarray]) -> np.ndarray:
        batch = np.stack(arrays_28x28, axis=0)[:, np.newaxis, :, :]
        tensor = torch.from_numpy(batch.astype(np.float32)).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            return torch.softmax(logits, dim=1).cpu().numpy()

    def predict_character(
        self,
        source: str | Path | bytes | BinaryIO | Image.Image | np.ndarray,
        top_k: int = 5,
    ) -> dict[str, object]:
        """Predict a single handwritten character with top-k candidates."""
        processed = preprocess_character_image(source)
        probs = self._infer_batch([processed])[0]
        top_indices = np.argsort(probs)[::-1][:top_k]
        top_predictions = [
            {"character": self.class_names[int(i)], "confidence": float(probs[int(i)])}
            for i in top_indices
        ]
        return {
            "character": top_predictions[0]["character"],
            "confidence": top_predictions[0]["confidence"],
            "top_k": top_predictions,
            "processed_image": processed,
        }

    def predict_word(
        self,
        source: str | Path | bytes | BinaryIO | Image.Image | np.ndarray,
    ) -> dict[str, object]:
        """Segment a multi-character image left-to-right and recognize the full sequence."""
        segments = segment_word_characters(source)
        if not segments:
            return {"word": "", "characters": []}

        bboxes = [seg[0] for seg in segments]
        crops = [seg[1] for seg in segments]
        probs_batch = self._infer_batch(crops)

        chars_info: list[dict[str, object]] = []
        predicted_chars: list[str] = []
        for bbox, probs, crop in zip(bboxes, probs_batch, crops):
            best_idx = int(np.argmax(probs))
            ch = self.class_names[best_idx]
            predicted_chars.append(ch)
            chars_info.append(
                {
                    "character": ch,
                    "confidence": float(probs[best_idx]),
                    "bbox": bbox,
                    "processed_image": crop,
                }
            )

        return {
            "word": "".join(predicted_chars),
            "characters": chars_info,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Recognize handwritten characters or words from an image.")
    parser.add_argument("--image", required=True, help="Path to an image file.")
    parser.add_argument("--word", action="store_true", help="Segment and recognize multiple characters.")
    args = parser.parse_args()

    predictor = CharacterPredictor()
    if args.word:
        res = predictor.predict_word(args.image)
        print(f"Predicted Word: {res['word']}")
        for idx, item in enumerate(res["characters"], start=1):
            print(f"  [{idx}] '{item['character']}' ({item['confidence'] * 100:.2f}%)")
    else:
        res = predictor.predict_character(args.image)
        print(f"Predicted Character: '{res['character']}' ({res['confidence'] * 100:.2f}% confidence)")
        print("Top 5 Candidates:")
        for cand in res["top_k"]:
            print(f"  '{cand['character']}' : {cand['confidence'] * 100:6.2f}%")


if __name__ == "__main__":
    main()
