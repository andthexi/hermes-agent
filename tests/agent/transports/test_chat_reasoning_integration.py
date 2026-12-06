"""Ordinary route mapping does not alter explicit child reasoning."""

import pytest

from agent import reasoning_effort
from agent.transports.chat_completions import ChatCompletionsTransport
from providers import get_provider_profile


@pytest.mark.parametrize("with_profile", [False, True])
@pytest.mark.parametrize("strict,sent", [(False, "high"), (True, "medium")])
def test_named_ordinary_route_mapping_leaves_strict_effort_exact(monkeypatch, with_profile, strict, sent):
    monkeypatch.setattr(reasoning_effort, "chat_endpoint_efforts", lambda *_: ("low", "high"))
    monkeypatch.setattr(reasoning_effort, "route_effort_overrides", lambda *_: {"medium": "high"})
    profile = get_provider_profile("custom") if with_profile else None
    if profile is not None:
        monkeypatch.setattr(profile, "supported_reasoning_efforts", lambda _: None)
        monkeypatch.setattr(profile, "build_api_kwargs_extras", lambda **kwargs: (
            {"reasoning": kwargs["reasoning_config"]}, {},
        ))
    config = {"enabled": True, "effort": "medium"}
    payload = ChatCompletionsTransport().build_kwargs(
        "fixture-model", [{"role": "user", "content": "go"}], None,
        provider_name="custom", provider_profile=profile, base_url="http://127.0.0.1:9/v1",
        supports_reasoning=True, reasoning_config=config, strict_reasoning_effort=strict,
        max_tokens=100, max_tokens_param_fn=lambda n: {"max_tokens": n},
    )
    assert payload["extra_body"]["reasoning"]["effort"] == sent
    assert config == {"enabled": True, "effort": "medium"}


def test_strict_declared_support_refuses_instead_of_applying_route_mapping(monkeypatch):
    profile = get_provider_profile("custom")
    assert profile is not None
    monkeypatch.setattr(profile, "supported_reasoning_efforts", lambda _: ("low", "high"))
    monkeypatch.setattr(reasoning_effort, "route_effort_overrides", lambda *_: {"medium": "high"})
    with pytest.raises(ValueError, match="unsupported"):
        ChatCompletionsTransport().build_kwargs(
            "fixture-model", [{"role": "user", "content": "go"}], None,
            provider_name="custom", provider_profile=profile, supports_reasoning=True,
            reasoning_config={"enabled": True, "effort": "medium"}, strict_reasoning_effort=True,
        )