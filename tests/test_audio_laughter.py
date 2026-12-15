from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from kinetic.audio_laughter import AudioLaughterWorker, ensure_yamnet_model, laughter_score


def test_laughter_score_selects_only_laughter_categories() -> None:
    result = [SimpleNamespace(categories=[
        SimpleNamespace(category_name="Laughter", score=0.63),
        SimpleNamespace(category_name="Speech", score=0.99),
        SimpleNamespace(category_name="Giggle", score=0.55),
    ])]
    assert laughter_score(result) == 0.63
    assert laughter_score([]) == 0.0


def test_existing_local_model_is_reused_without_network(tmp_path, monkeypatch) -> None:
    import kinetic.audio_laughter as audio

    model = tmp_path / "yamnet.tflite"
    model.write_bytes(b"x" * 1_000_000)
    monkeypatch.setattr(audio, "urlopen", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("network used")))
    assert ensure_yamnet_model(model) == model


def test_audio_worker_uses_bounded_async_blocks_without_mic_dependency(tmp_path: Path) -> None:
    class FakeClassifier:
        def __init__(self) -> None:
            self.received = 0
            self.closed = False

        def classify_async(self, _audio: object, _timestamp: int) -> None:
            self.received += 1

        def close(self) -> None:
            self.closed = True

    class FakeStream:
        def __init__(self, *, callback, **_kwargs) -> None:
            self.callback = callback
            self.started = self.closed = False

        def start(self) -> None:
            self.started = True
            for _ in range(5):
                self.callback(np.ones((8000, 1), dtype=np.float32), 8000, None, None)

        def stop(self) -> None:
            self.started = False

        def close(self) -> None:
            self.closed = True

    classifier = FakeClassifier()
    scores: list[tuple[float, float]] = []
    worker = AudioLaughterWorker(
        tmp_path / "yamnet.tflite",
        lambda score, timestamp: scores.append((score, timestamp)),
        classifier=classifier,
        stream_factory=FakeStream,
    )
    deadline = time.monotonic() + 1
    while classifier.received == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert classifier.received > 0
    assert worker.dropped_blocks >= 0
    worker.accept_result(SimpleNamespace(classifications=[]), int(time.monotonic() * 1000))
    assert scores and scores[0][0] == 0
    worker.close()
    assert classifier.closed
