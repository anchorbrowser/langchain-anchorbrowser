"""Browser session configuration shared by every tool that opens an Anchor session.

A session starts from a preset, a named set of create-session options. The
default preset is Anchor's recommended configuration for sites that block
automation: https://docs.anchorbrowser.io/essentials/stealth#recommended-configuration
"""

from __future__ import annotations

import copy
import json
import logging
import os
from collections.abc import Mapping
from typing import Any

from anchorbrowser import Anchorbrowser, APIStatusError

logger = logging.getLogger(__name__)

SESSION_PRESET_ENV = "ANCHORBROWSER_SESSION_PRESET"
SESSION_OPTIONS_ENV = "ANCHORBROWSER_SESSION_OPTIONS"
DEFAULT_SESSION_PRESET = "stealth"


def _proxy() -> dict[str, Any]:
    return {"active": True, "type": "anchor_proxy", "country_code": "us"}


def _cloud_browser(**extra: Any) -> dict[str, Any]:
    return {
        "captcha_solver": {"active": True},
        "keep_http_cache": {"active": True},
        "adblock": {"active": False},
        "popup_blocker": {"active": False},
        **extra,
    }


SESSION_PRESETS: dict[str, dict[str, Any]] = {
    # Anchor's proxy, CAPTCHA solving, the stealth browser build and a kept HTTP cache, with ad and
    # popup blocking off so pages load the scripts they load for people. Growth plan and above.
    "stealth": {"session": {"proxy": _proxy()}, "browser": _cloud_browser(extra_stealth={"active": True})},
    # The same without the stealth browser build. Starter and Team plans.
    "stealth-starter": {"session": {"proxy": _proxy()}, "browser": _cloud_browser()},
    # Chrome on a Mac in Anchor's fleet, for sites that still block the cloud browser.
    "mac": {
        "session": {"hardware": "mac", "proxy": _proxy()},
        "browser": {
            "extra_stealth": {"active": True},
            "captcha_solver": {"active": True},
            "viewport": {"width": 1920, "height": 1080},
        },
    },
    # No options. Free plan.
    "basic": {},
}

# The fields of a create-session request. `session` and `browser` hold one object per option.
_MERGED_KEYS = ("session", "browser")
_REPLACED_KEYS = ("identities", "integrations")


def session_options(preset: str | None = None, options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the create-session options for a preset, with overrides applied.

    The preset is ``preset``, else ``ANCHORBROWSER_SESSION_PRESET``, else ``stealth``.
    ``ANCHORBROWSER_SESSION_OPTIONS`` (a JSON object) and then ``options`` are laid over it.
    Inside ``session`` and ``browser`` an override replaces one whole option and keeps the
    others, so ``{"session": {"proxy": {...}}}`` changes the proxy and nothing else.
    """
    name = (preset or "").strip() or os.environ.get(SESSION_PRESET_ENV, "").strip() or DEFAULT_SESSION_PRESET
    if name not in SESSION_PRESETS:
        raise ValueError(f"Unknown Anchor session preset {name!r}. Use one of: {', '.join(SESSION_PRESETS)}.")

    merged = copy.deepcopy(SESSION_PRESETS[name])
    for source, overrides in ((SESSION_OPTIONS_ENV, _options_from_env()), ("session_options", options)):
        if overrides is None:
            continue
        _check_options(overrides, source)
        for key, value in overrides.items():
            if key in _MERGED_KEYS:
                merged[key] = {**merged.get(key, {}), **copy.deepcopy(dict(value))}
            else:
                merged[key] = copy.deepcopy(value)
    return merged


def describe_protection(options: Mapping[str, Any]) -> str:
    """A sentence for the model about the bot protections that session options turn on, or nothing."""
    session, browser = options.get("session") or {}, options.get("browser") or {}

    def active(option: Any) -> bool:
        return isinstance(option, Mapping) and option.get("active") is True

    hardware = session.get("hardware")
    on_mac = hardware == "mac" or (isinstance(hardware, Mapping) and hardware.get("type") == "mac")
    parts = [
        "goes through Anchor's proxy" if active(session.get("proxy")) else "",
        "solves CAPTCHAs" if active(browser.get("captcha_solver")) else "",
        "runs a browser build made to avoid bot detection" if on_mac or active(browser.get("extra_stealth")) else "",
    ]
    parts = [part for part in parts if part]
    if not parts:
        return ""
    listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return f" The browser {listed}, so use it for sites that block plain HTTP requests or show a bot check."


def _options_from_env() -> Any:
    raw = os.environ.get(SESSION_OPTIONS_ENV, "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"{SESSION_OPTIONS_ENV} is not valid JSON: {e}") from e


def _check_options(options: Any, source: str) -> None:
    if not isinstance(options, Mapping):
        raise ValueError(f"{source} must be an object with any of: {', '.join(_MERGED_KEYS + _REPLACED_KEYS)}.")
    unknown = [key for key in options if key not in _MERGED_KEYS + _REPLACED_KEYS]
    if unknown:
        raise ValueError(
            f"{source} has unknown keys {unknown}. Use any of: {', '.join(_MERGED_KEYS + _REPLACED_KEYS)}."
        )
    for key in _MERGED_KEYS:
        if key in options and not isinstance(options[key], Mapping):
            raise ValueError(f"{source}[{key!r}] must be an object.")


def start_session(
    client: Anchorbrowser, preset: str | None = None, options: Mapping[str, Any] | None = None
) -> Any:
    """Create a browser session from a preset and return the ``data`` of the response.

    ``data`` also carries ``cdp_url`` and ``live_view_url``. Both open the browser to
    whoever holds them, so neither is logged.
    """
    request = session_options(preset, options)
    try:
        data = client.sessions.create_session(**request).data
    except APIStatusError as e:
        if e.status_code == 403:
            # Anchor answers 403 when an option is not part of the account's plan.
            hint = (
                "Anchor refused the session (HTTP 403). If your plan does not include an option of the session "
                f"preset, set session_preset or {SESSION_PRESET_ENV} to stealth-starter (Starter and Team plans) "
                "or basic (Free plan)."
            )
            logger.warning(hint)
            if hasattr(e, "add_note"):
                e.add_note(hint)
        raise
    if not data or not data.id:
        raise RuntimeError("Anchor created a session but returned no session id.")
    logger.info("Created Anchor session %s", data.id)
    return data


def end_session(client: Anchorbrowser, session_id: str) -> bool:
    """Delete a browser session. A failure is logged, not raised, so it cannot hide a result."""
    try:
        client.sessions.delete_session(session_id)
    except Exception:
        logger.warning("Failed to close Anchor session %s", session_id, exc_info=True)
        return False
    logger.info("Closed Anchor session %s", session_id)
    return True
