from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError
from pydantic_settings import BaseSettings

from pymmcore_gui import _settings
from pymmcore_gui._settings import MMGuiUserPrefsSource, SettingsV1


def test_settings() -> None:
    settings = SettingsV1()
    assert settings.version == "1.0"
    assert settings.version_tuple == (1, 0, "")

    # settings ignores unrecognized fields
    # (this is important for backwards compatibility)
    v = SettingsV1(random_value="asdf")  # pyright: ignore[reportCallIssue]
    assert not hasattr(v, "random_value")


def test_settings_update() -> None:
    settings = SettingsV1()
    received: list[frozenset[str]] = []
    events = _settings.settings_events()

    def _on_changed(names: frozenset[str]) -> None:
        received.append(names)

    events.changed.connect(_on_changed)
    try:
        # only the fields that actually changed are reported, values are coerced
        changed = settings.update(
            accumulation_number=3, last_config="cfg.cfg", fallback_to_demo_config=False
        )
        assert changed == {"accumulation_number", "last_config"}
        assert settings.accumulation_number == 3
        assert settings.last_config == Path("cfg.cfg")
        assert received == [changed]

        # no change, no notification
        assert not settings.update(accumulation_number=3)
        assert len(received) == 1

        # invalid values are rejected, and nothing at all is applied
        with pytest.raises(ValidationError):
            settings.update(send_error_reports=True, accumulation_number=0)
        assert settings.accumulation_number == 3
        assert settings.send_error_reports is None
        with pytest.raises(ValidationError):
            settings.update(not_a_setting=1)
        assert len(received) == 1
    finally:
        events.changed.disconnect(_on_changed)


def test_user_settings(tmp_path: Path) -> None:
    fake_settings = tmp_path / "settings.json"
    with patch.object(_settings, "SETTINGS_FILE_NAME", fake_settings):
        assert not MMGuiUserPrefsSource.exists()
        assert MMGuiUserPrefsSource.values() == {}

        fake_settings.touch()
        assert MMGuiUserPrefsSource.exists()
        assert MMGuiUserPrefsSource(BaseSettings)() == {}

        # test unrecognized fields are ignored
        fake_settings.write_text('{"a": 1}')
        with pytest.warns(RuntimeWarning, match="not found in model"):
            assert MMGuiUserPrefsSource(BaseSettings)() == {"a": 1}

        # test that the presence of invalid fields don't invalidate
        # the entire settings file
        fake_settings.write_text(
            '{"window": {"geometry": "AAAC", "window_state": [1,2,3] } }'
        )
        with pytest.warns(
            RuntimeWarning, match="Could not validate key 'window_state'"
        ):
            assert MMGuiUserPrefsSource(BaseSettings)() == {
                "window": {"geometry": "AAAC"}
            }

        # test invalid json doesn't ruin everything
        fake_settings.write_text("[]")
        with pytest.warns(RuntimeWarning, match="Failed to read settings"):
            assert MMGuiUserPrefsSource(BaseSettings)() == {}

        obj = SettingsV1.instance()
        assert obj.auto_load_last_config is None
        obj.auto_load_last_config = True
        with patch("pymmcore_gui._settings.TESTING", False):
            obj.flush(timeout=0.2)

        txt = fake_settings.read_text()
        obj2 = SettingsV1.model_validate_json(txt)
        assert obj2.auto_load_last_config is True

        assert fake_settings.exists()
        with patch("pymmcore_gui._settings.TESTING", False):
            _settings.reset_to_defaults()
        assert not fake_settings.exists()
