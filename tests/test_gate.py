from v2s.gate import FAIL, PASS, UNPROVEN, Gate


def test_empty_gate_fails():
    assert Gate().verdict == FAIL


def test_unproven_is_not_a_pass():
    g = Gate()
    g.passed("a", "fine")
    g.unproven("b", "no check length")
    assert g.verdict == UNPROVEN


def test_any_fail_fails():
    g = Gate()
    g.passed("a", "fine")
    g.unproven("b", "not measured")
    g.failed("c", "broken")
    assert g.verdict == FAIL


def test_info_alone_passes_nothing_extra():
    g = Gate()
    g.passed("a", "fine")
    g.info("b", "a note")
    assert g.verdict == PASS


def test_limit():
    g = Gate()
    g.limit("under", 0.5, 1.0, "error")
    g.limit("over", 0.7, 0.6, "share", below=False)
    assert [c["status"] for c in g.checks] == [PASS, PASS]
    g.limit("too big", 2.0, 1.0, "error", unit=" px")
    assert g.checks[-1]["status"] == FAIL and "limit ≤ 1 px" in g.checks[-1]["detail"]


def test_missing_value_is_unproven():
    g = Gate()
    g.limit("x", None, 1.0, "error")
    assert g.checks[0]["status"] == UNPROVEN
