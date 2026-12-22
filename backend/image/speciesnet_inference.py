from time import perf_counter
from pathlib import Path
from uuid import uuid4
import numpy as np
import torch
from PIL import Image, ImageOps
from speciesnet import SpeciesNet, BBox

POOL = "SpeciesNet/efficientnetv2-m/avg_pool/Mean_Squeeze__3825"


def taxon(label, score):
    fields = label.split(";")
    return dict(common=fields[-1], scientific=" ".join(fields[4:6]).strip().capitalize(),
                label=label, score=float(score))


class Model:
    def __init__(self, root):
        self.pipeline = SpeciesNet(str(root.resolve()), geofence=False)
        self.net = self.pipeline.classifier.model
        self.net.eval().requires_grad_(False)
        self.pool = getattr(self.net, POOL)
        self.dimension = self.net.initializers.onnx_initializer_135.shape[0]

    def predict(self, path):
        return self._run(path, False)[0]

    def extract(self, path):
        """Return official predictions and one row per retained animal box."""
        return self._run(path, True)

    def fixed_features(self, image, boxes):
        """Reapply original normalized boxes for controlled degradation comparisons."""
        crops = self.pipeline.classifier.preprocess(image, [BBox(*b) for b in boxes])
        rows = []
        with self.pool.register_forward_hook(lambda m, args, out: rows.extend(out.detach().cpu().numpy().copy())):
            with torch.no_grad():
                self.pipeline.classifier.predict("fixed.png", crops, num_classes=5)
        return np.stack(rows)

    def _run(self, path, capture):
        clean = Path("uploads").resolve() / (uuid4().hex + ".png")
        try:
            return self._infer(path, clean, capture)
        finally:
            clean.unlink(missing_ok=True)

    def _infer(self, path, clean, capture):
        start = perf_counter()
        try:
            with Image.open(path) as im:
                if im.format not in ("PNG", "JPEG", "WEBP") or im.width * im.height > 24000000:
                    raise ValueError("Choose a JPEG, PNG or WebP up to 24 megapixels.")
                ImageOps.exif_transpose(im).convert("RGB").save(clean)
        except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError("Cannot decode this image.") from exc
        ready = perf_counter()
        rows = []
        def collect(module, inputs, output):
            rows.extend(output.detach().cpu().numpy().copy())
        hook = self.pool.register_forward_hook(collect) if capture else None
        try:
            output = self.pipeline.predict(filepaths=[str(clean)], run_mode="single_thread",
                                           batch_size=1, max_classifications_per_detection=5)
        finally:
            if hook is not None:
                hook.remove()
        elapsed = perf_counter() - ready
        item = output["predictions"][0]
        if item.get("failures"):
            raise RuntimeError(str(item["failures"]))
        regions = []
        vectors = []
        # The single-thread pipeline classifies in detection order, including nonanimals.
        classified = [d for d in item.get("detections", []) if d.get("raw_classifications")]
        if capture and len(classified) != len(rows):
            raise RuntimeError("SpeciesNet crop/feature alignment mismatch")
        for index, detection in enumerate(classified):
            if str(detection["category"]) != "1" or detection["conf"] < 0.2:
                continue
            raw = detection.get("raw_classifications", {})
            top = [taxon(c, s) for c, s in zip(raw.get("classes", []), raw.get("scores", []))]
            final = detection.get("processed_classification")
            if capture:
                vectors.append(rows[index])
            regions.append(dict(crop_id=index, bbox=detection["bbox"], confidence=float(detection["conf"]),
                                top=top[:5], prediction=taxon(final["class"], final["score"]) if final else None))
        result = dict(regions=regions, threshold=0.2, inference_s=elapsed, preprocessing_s=ready-start)
        return result, np.asarray(vectors, dtype=np.float32).reshape(-1, self.dimension)
