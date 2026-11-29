from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import httpx

DecisionType = Literal["APPROVE", "OBSERVE", "IGNORE"]


@dataclass
class PendingSignal:
    signal_id: str
    summary: str
    created_at: datetime


@dataclass(frozen=True)
class HitlDecision:
    signal_id: str
    decision: DecisionType
    reason: str
    decided_at: datetime
    channel: str


class HitlQueue:
    """CLI 로컬 승인 및 Telegram Bot getUpdates 큐 폴링(VM 비가동 시간대 응답 유실 방지)."""

    def __init__(
        self,
        mode: str = "cli",
        bot_token: str = "",
        chat_id: str = "",
        timeout_hours: int = 24,
    ) -> None:
        self.mode = mode
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.timeout_hours = timeout_hours
        self.last_update_id: int = 0
        self.pending: dict[str, PendingSignal] = {}
        self.decisions: dict[str, HitlDecision] = {}

    def enqueue(self, signal_id: str, summary: str, created_at: datetime | None = None) -> None:
        ts = created_at or datetime.now(timezone.utc)
        self.pending[signal_id] = PendingSignal(signal_id=signal_id, summary=summary, created_at=ts)
        if self.mode == "telegram" and self.bot_token and self.chat_id:
            self._send_telegram_prompt(signal_id, summary)

    def _send_telegram_prompt(self, signal_id: str, summary: str) -> None:
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        keyboard = {
            "inline_keyboard": [
                [
                    {"text": "가상 진입/청산 승인", "callback_data": f"APPROVE:{signal_id}"},
                    {"text": "관찰", "callback_data": f"OBSERVE:{signal_id}"},
                    {"text": "무시", "callback_data": f"IGNORE:{signal_id}"},
                ]
            ]
        }
        httpx.post(
            url,
            json={"chat_id": self.chat_id, "text": summary, "reply_markup": keyboard},
            timeout=15.0,
        ).raise_for_status()

    def submit_cli_decision(
        self,
        signal_id: str,
        decision: DecisionType,
        reason: str = "",
        decided_at: datetime | None = None,
    ) -> HitlDecision:
        dec = HitlDecision(
            signal_id=signal_id,
            decision=decision,
            reason=reason,
            decided_at=decided_at or datetime.now(timezone.utc),
            channel="cli",
        )
        self.decisions[signal_id] = dec
        self.pending.pop(signal_id, None)
        return dec

    def poll_telegram_updates(
        self, updates_override: list[dict[str, Any]] | None = None
    ) -> list[HitlDecision]:
        """Harvest queued inline-button replies via getUpdates (or mock updates in tests)."""
        if updates_override is not None:
            updates = updates_override
        else:
            if not self.bot_token:
                return []
            url = f"https://api.telegram.org/bot{self.bot_token}/getUpdates"
            resp = httpx.get(url, params={"offset": self.last_update_id + 1, "timeout": 0}, timeout=15.0)
            resp.raise_for_status()
            updates = resp.json().get("result", [])

        harvested: list[HitlDecision] = []
        for upd in updates:
            uid = int(upd.get("update_id", 0))
            if uid > self.last_update_id:
                self.last_update_id = uid
            cb = upd.get("callback_query") or {}
            data = str(cb.get("data", ""))
            if ":" not in data:
                continue
            action, sig_id = data.split(":", 1)
            if action not in ("APPROVE", "OBSERVE", "IGNORE") or sig_id not in self.pending:
                continue
            dec = HitlDecision(
                signal_id=sig_id,
                decision=action,  # type: ignore[arg-type]
                reason="telegram_inline_button",
                decided_at=datetime.now(timezone.utc),
                channel="telegram",
            )
            self.decisions[sig_id] = dec
            self.pending.pop(sig_id, None)
            harvested.append(dec)
        return harvested

    def expire_stale_signals(self, now_utc: datetime | None = None) -> list[HitlDecision]:
        """Auto-resolve signals unanswered for >= timeout_hours to OBSERVE."""
        now = now_utc or datetime.now(timezone.utc)
        cutoff = now - timedelta(hours=self.timeout_hours)
        expired: list[HitlDecision] = []
        for sig_id in list(self.pending.keys()):
            if self.pending[sig_id].created_at <= cutoff:
                dec = HitlDecision(
                    signal_id=sig_id,
                    decision="OBSERVE",
                    reason="TIMEOUT_24H",
                    decided_at=now,
                    channel="timeout",
                )
                self.decisions[sig_id] = dec
                self.pending.pop(sig_id, None)
                expired.append(dec)
        return expired
