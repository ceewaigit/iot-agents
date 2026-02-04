import asyncio

import pytest

from iot_agent.hardware.serial_client import SerialClient


@pytest.mark.asyncio
async def test_read_data_line_zero_timeout_does_not_call_read_line(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SerialClient(port="dummy")

    async def _boom(*args, **kwargs):  # pragma: no cover
        raise AssertionError("_read_line should not be called when timeout<=0")

    monkeypatch.setattr(client, "_read_line", _boom)

    with pytest.raises(asyncio.TimeoutError):
        await client._read_data_line(timeout=0, max_lines=10)


@pytest.mark.asyncio
async def test_read_data_line_timeout_is_overall_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SerialClient(port="dummy")
    calls = {"count": 0}

    async def _timeout(*args, **kwargs):
        calls["count"] += 1
        raise asyncio.TimeoutError()

    monkeypatch.setattr(client, "_read_line", _timeout)

    with pytest.raises(asyncio.TimeoutError):
        await client._read_data_line(timeout=0.01, max_lines=10)

    assert calls["count"] == 1

