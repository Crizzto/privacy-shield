from __future__ import annotations

import pytest

from privacy_shield.__main__ import main


def test_cli_imports_and_help_exits_cleanly() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
