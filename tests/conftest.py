from __future__ import annotations

import pytest

@pytest.fixture(autouse=True)
def use_local_summarizer_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    del monkeypatch
