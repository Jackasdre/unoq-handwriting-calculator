"""Turn recognized symbols into a number, safely (no eval()).

tokens: list like ["1", "2", "+", "3", "×", "4", "="]
Grammar:  expr := term (("+" | "-") term)*
          term := factor (("×" | "÷") factor)*
          factor := "-" factor | NUMBER
Uses Fraction so 1÷3×3 gives exactly 1.
"""
from fractions import Fraction


class CalcError(Exception):
    pass


def _lex(tokens):
    toks = list(tokens)
    if toks and toks[-1] == "=":           # "12+3=" : trailing = is optional
        toks.pop()
    out, num = [], ""
    for t in toks:
        if t.isdigit():
            num += t
        else:
            if num:
                out.append(int(num)); num = ""
            if t == "=":
                raise CalcError("= 只能寫在最後")
            out.append(t)
    if num:
        out.append(int(num))
    if not out:
        raise CalcError("沒有算式")
    return out


def evaluate(tokens):
    toks = _lex(tokens)
    pos = 0

    def peek():
        return toks[pos] if pos < len(toks) else None

    def take():
        nonlocal pos
        pos += 1
        return toks[pos - 1]

    def factor():
        t = peek()
        if t == "-":
            take()
            return -factor()
        if isinstance(t, int):
            take()
            return Fraction(t)
        raise CalcError("運算符號的位置不對" if t is not None else "算式不完整")

    def term():
        v = factor()
        while peek() in ("×", "÷"):
            op = take()
            r = factor()
            if op == "×":
                v *= r
            else:
                if r == 0:
                    raise CalcError("不能除以 0")
                v /= r
        return v

    def expr():
        v = term()
        while peek() in ("+", "-"):
            op = take()
            r = term()
            v = v + r if op == "+" else v - r
        return v

    v = expr()
    if pos != len(toks):
        raise CalcError("運算符號的位置不對")
    return v


def fmt(v: Fraction, max_dec=4):
    """Integer if exact, otherwise up to 4 decimals (trailing zeros removed)."""
    if v.denominator == 1:
        return str(v.numerator)
    s = f"{float(v):.{max_dec}f}".rstrip("0").rstrip(".")
    return s


if __name__ == "__main__":
    cases = [("12+3=", "15"), ("2+3×4", "14"), ("10÷4", "2.5"), ("1÷3×3", "1"),
             ("-5+2", "-3"), ("7-10=", "-3"), ("2×-3", "-6"), ("22÷7", "3.1429"), ("100", "100")]
    for s, want in cases:
        got = fmt(evaluate(list(s)))
        assert got == want, (s, got, want)
    for bad in ["1÷0", "1++", "×2", "1=2", "", "="]:
        try:
            evaluate(list(bad)); raise AssertionError(bad)
        except CalcError as e:
            print(f"{bad!r:8} -> {e}")
    print("all expr tests passed")
