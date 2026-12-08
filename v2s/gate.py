"""Gates: every stage ends in one. A check is PASS, FAIL, UNPROVEN or INFO.

UNPROVEN is never a pass: it means nothing measured the thing (no check length was filmed, two estimators disagree, the
surface was never seen). A stage with any FAIL stops the run. A stage with UNPROVEN checks lets the run go on, and every
later report carries them forward, so nobody reads them as passes.
"""
from __future__ import annotations

PASS, FAIL, UNPROVEN, INFO = "PASS", "FAIL", "UNPROVEN", "INFO"


class Gate:
    def __init__(self):
        self.checks: list[dict] = []

    def add(self, name: str, status: str, detail: str, **numbers) -> None:
        assert status in (PASS, FAIL, UNPROVEN, INFO), status
        self.checks.append(dict(name=name, status=status, detail=detail, **numbers))

    def passed(self, name, detail, **n):
        self.add(name, PASS, detail, **n)

    def failed(self, name, detail, **n):
        self.add(name, FAIL, detail, **n)

    def unproven(self, name, detail, **n):
        self.add(name, UNPROVEN, detail, **n)

    def info(self, name, detail, **n):
        self.add(name, INFO, detail, **n)

    def limit(self, name: str, value: float, limit: float, detail: str, *, below: bool = True, unit: str = "") -> None:
        """PASS when value is under (or, with below=False, over) the limit. A missing value is UNPROVEN, never a pass."""
        if value is None:
            self.unproven(name, f"{detail}: not measured", limit=limit, unit=unit)
            return
        ok = value <= limit if below else value >= limit
        sign = "≤" if below else "≥"
        self.add(name, PASS if ok else FAIL, f"{detail}: {value:.4g}{unit} (limit {sign} {limit:g}{unit})",
                 value=value, limit=limit, unit=unit)

    @property
    def verdict(self) -> str:
        statuses = {c["status"] for c in self.checks}
        if not self.checks:
            return FAIL  # a gate that checked nothing is not a pass
        if FAIL in statuses:
            return FAIL
        if UNPROVEN in statuses:
            return UNPROVEN
        return PASS

    def lines(self) -> list[str]:
        return [f"{c['status']:9} {c['name']}: {c['detail']}" for c in self.checks]
