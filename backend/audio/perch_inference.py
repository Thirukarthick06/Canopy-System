import csv
from math import gcd
from time import perf_counter

import numpy as np
from scipy.signal import resample_poly
from scipy.special import softmax
import soundfile as sf
import tensorflow as tf

RATE = 32000
WINDOW = RATE * 5


def column(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        next(rows)
        return [row[0] for row in rows]


class Model:
    def __init__(self, root):
        tf.experimental.numpy.experimental_enable_numpy_behavior()
        self.model = tf.saved_model.load(str(root))
        self.run = self.model.signatures["serving_default"]
        spec = self.run.structured_input_signature[1]["inputs"]
        if not spec.shape.is_compatible_with([1, WINDOW]):
            raise RuntimeError(f"Unexpected Perch input {spec}")
        self.labels = column(root / "assets/labels.csv")
        self.codes = column(root / "assets/perch_v2_ebird_classes.csv")
        if len(self.labels) != len(self.codes) or len(self.labels) != self.run.structured_outputs["label"].shape[-1]:
            raise RuntimeError("Perch label count does not match model")
        # In this release binomials contain a space and FSD50K uses underscores.
        mask = np.array([" " in label for label in self.labels])
        self.species = np.flatnonzero(mask)
        self.events = np.flatnonzero(~mask)
        self.names = {}
        lookup = root / "common.csv"
        if lookup.exists():
            with lookup.open(encoding="utf-8-sig") as f:
                self.names = dict(csv.reader(f))

    def rank(self, logits, scores, indices):
        best = indices[np.argsort(-scores[indices])[:5]]
        return [dict(label=self.labels[i], scientific=self.labels[i] if " " in self.labels[i] else "",
                     common=self.names.get(self.codes[i], ""), score=float(scores[i]),
                     logit=float(logits[i])) for i in best]

    def predict(self, path):
        return self.extract(path)[0]

    @staticmethod
    def decode(path):
        try:
            with sf.SoundFile(path) as f:
                if f.format not in ("WAV", "WAVEX", "FLAC", "OGG", "MP3") or not len(f):
                    raise ValueError("Unsupported or empty recording.")
                rate = f.samplerate
                if not 8000 <= rate <= 192000 or f.channels > 8 or len(f) > rate*600:
                    raise ValueError("Audio must be 8–192 kHz, up to 8 channels and 10 minutes.")
                mono = np.concatenate([block.mean(axis=1) for block in
                                       f.blocks(blocksize=65536, dtype="float32", always_2d=True)])
        except (sf.LibsndfileError, OSError) as exc:
            raise ValueError("Cannot decode this audio recording.") from exc
        if not mono.size or not np.isfinite(mono).all():
            raise ValueError("Invalid audio samples.")
        duration = len(mono) / rate
        factor = gcd(rate, RATE)
        return resample_poly(mono, RATE//factor, rate//factor), duration

    def extract(self, path):
        """Return predictions and unnormalized window embeddings from one pass."""
        start = perf_counter()
        signal, duration = self.decode(path)
        signal = np.pad(signal, (0, -len(signal) % WINDOW))
        prep = perf_counter() - start
        windows = []
        vectors = []
        all_scores = []
        all_logits = []
        peak = np.full(len(self.labels), -1.0, dtype=np.float32)
        peak_logits = np.zeros_like(peak)
        elapsed = 0
        for n, samples in enumerate(signal.reshape(-1, WINDOW)):
            tick = perf_counter()
            output = self.run(inputs=tf.constant(samples[None, :]))
            logits = output["label"].numpy()[0]
            vectors.append(output["embedding"].numpy()[0])
            elapsed += perf_counter() - tick
            scores = softmax(logits)
            all_scores.append(scores)
            all_logits.append(logits)
            peak_logits = np.where(scores > peak, logits, peak_logits)
            np.maximum(peak, scores, out=peak)
            windows.append(dict(start=n*5, end=min(duration, (n+1)*5),
                                top=self.rank(logits, scores, self.species), events=self.rank(logits, scores, self.events)))
        top = self.rank(peak_logits, peak, self.species)
        matrix = np.stack(all_scores)
        raw = np.stack(all_logits)
        for candidate in top:
            i = self.labels.index(candidate["label"])
            best = windows[int(matrix[:, i].argmax())]
            count = sum(any(p["label"] == candidate["label"] for p in w["top"]) for w in windows)
            candidate.update(peak=candidate["score"], mean=float(matrix[:, i].mean(dtype=np.float64)),
                             appearances=count, occurrence=count/len(windows),
                             strongest_start=best["start"], strongest_end=best["end"],
                             max_logit=float(raw[:, i].max()))
        raw_best = raw.max(axis=0)
        raw_order = self.species[np.argsort(-raw_best[self.species])[:5]]
        result = dict(duration=duration, windows=windows, top=top,
                      raw_candidates=[dict(label=self.labels[i], logit=float(raw_best[i])) for i in raw_order],
                      events=self.rank(peak_logits, peak, self.events), preprocessing_s=prep, inference_s=elapsed)
        if hasattr(self, "benchmark_labels"):
            result["restricted"] = sorted((s for s in self.benchmark_labels if s in self.labels),
                                          key=lambda s: -peak[self.labels.index(s)])
        return result, np.stack(vectors)
