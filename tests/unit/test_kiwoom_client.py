from __future__ import annotations

import pytest

from core.assets.kiwoom_client import KiwoomRestClient
from core.config import KiwoomConfig


@pytest.mark.asyncio
async def test_kiwoom_balance_path_must_be_configured() -> None:
    client = KiwoomRestClient(
        KiwoomConfig(
            enabled=True,
            app_key="app",
            secret_key="secret",
            account_no="123",
            domestic_balance_path=None,
        )
    )

    with pytest.raises(RuntimeError, match="KIWOOM_DOMESTIC_BALANCE_PATH"):
        await client.get_account_snapshot()
