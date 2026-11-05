"""Session-wide isolation for tests that touch auto-labeling state.

``AutoLabelingWidget`` schedules ``_restore_last_session`` on a zero-delay
timer, and that handler can raise a modal dialog. Any test that pumps the
event loop would then block on the developer's real saved model, so every
test points the store at a directory that cannot exist instead of the
user's profile.
"""

import os
import tempfile

import pytest

from anylabeling.services.auto_labeling import state_store


@pytest.fixture(autouse=True)
def _isolate_state_store(monkeypatch, tmp_path):
    """Point state_store at a per-test temp file."""
    target = tmp_path / "auto_labeling_state.json"
    monkeypatch.setattr(state_store, "state_path", lambda: str(target))
    return target
