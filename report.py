"""
Tiny console formatting helpers for run_all.py (no extra packages).

    step(3, "Main projection model")
    ok("Loaded 54,332 player-weeks")
    warn("ESPN_S2 not set")
    show_table(df, ["name", "pred_median"], title="Roster", formats={"pred_median": "{:.1f}"})
"""

import os
import sys
import time

import pandas as pd

# Colors work in Windows Terminal, the VS Code terminal and VS Code's
# interactive window. Set NO_COLOR=1 to turn them off.
if os.name == "nt":
    os.system("")  # enables ANSI escape handling in classic Windows consoles
_USE_COLOR = not os.environ.get("NO_COLOR")


def _c(code, text):
    return f"\033[{code}m{text}\033[0m" if _USE_COLOR else str(text)


def bold(text):
    return _c("1", text)


def dim(text):
    return _c("2", text)


def green(text):
    return _c("32", text)


def yellow(text):
    return _c("33", text)


def red(text):
    return _c("31", text)


def cyan(text):
    return _c("36", text)


_STEP_START = {}
WARNINGS = []


def step(number, title, subtitle=""):
    line = "=" * 78
    print()
    print(cyan(line))
    print(cyan(bold(f" STEP {number}  {title}")))
    if subtitle:
        print(dim(f"         {subtitle}"))
    print(cyan(line))
    _STEP_START[number] = time.time()


def done(number):
    took = time.time() - _STEP_START.get(number, time.time())
    print(dim(f"  ... step {number} finished in {took:,.1f}s"))


def ok(message):
    print(f"  {green('✔')} {message}")


def warn(message):
    WARNINGS.append(message)
    print(f"  {yellow('!')} {yellow(message)}")


def fail(message):
    WARNINGS.append(message)
    print(f"  {red('✘')} {red(message)}")


def info(message):
    print(f"  {dim('·')} {message}")


def check(condition, good, bad):
    """Print a ✔ or ! line depending on `condition`; returns the condition."""
    (ok if condition else warn)(good if condition else bad)
    return bool(condition)


def _fmt(value, fmt):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if fmt:
        try:
            return fmt.format(value)
        except (ValueError, TypeError):
            return str(value)
    if isinstance(value, float):
        return f"{value:,.2f}"
    return str(value)


def show_table(df, columns=None, title=None, formats=None, max_rows=40, headers=None, max_width=42):
    """Print a boxed table. formats: {column: "{:.1f}"}; headers: {column: "Label"}."""
    if df is None or len(df) == 0:
        info("(nothing to show)")
        return
    formats = formats or {}
    headers = headers or {}
    columns = [c for c in (columns or list(df.columns)) if c in df.columns]
    if isinstance(df.index, pd.MultiIndex) or df.index.name or not isinstance(df.index, pd.RangeIndex):
        if columns == list(df.columns) and not isinstance(df.index, pd.RangeIndex):
            df = df.reset_index()
            columns = list(df.columns)
    rows = df[columns].head(max_rows)
    cells = [[_fmt(v, formats.get(c))[:max_width] for c, v in zip(columns, r)] for r in rows.itertuples(index=False)]
    labels = [str(headers.get(c, c))[:max_width] for c in columns]
    widths = [max([len(labels[i])] + [len(r[i]) for r in cells]) for i in range(len(columns))]
    numeric = [pd.api.types.is_numeric_dtype(rows[c]) for c in columns]

    def line(left, mid, right):
        return left + mid.join("─" * (w + 2) for w in widths) + right

    def fmt_row(values, is_header=False):
        parts = []
        for v, w, num in zip(values, widths, numeric):
            text = v.rjust(w) if (num and not is_header) else v.ljust(w)
            parts.append(" " + (bold(text) if is_header else text) + " ")
        return "│" + "│".join(parts) + "│"

    if title:
        print(f"\n  {bold(title)}")
    print("  " + line("┌", "┬", "┐"))
    print("  " + fmt_row(labels, is_header=True))
    print("  " + line("├", "┼", "┤"))
    for r in cells:
        print("  " + fmt_row(r))
    print("  " + line("└", "┴", "┘"))
    if len(df) > max_rows:
        print(dim(f"  ... {len(df) - max_rows} more rows"))


def summary_of_warnings():
    if not WARNINGS:
        ok("No warnings")
        return
    print(f"\n  {bold(yellow(f'{len(WARNINGS)} warning(s) during the run:'))}")
    for message in WARNINGS:
        print(f"   - {message}")
