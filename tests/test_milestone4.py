# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""Milestone 4 unit tests: quad vars/funcs, JSON+.npz )save/)load, SymbolProxy, )py console & interop."""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from napl import (
    AplDomainError,
    AplImplicitError,
    AplLimitError,
    AplRankError,
    AplSyntaxError,
    AplValueError,
    Session,
)
from napl.userfunc import SessionExit


def _define(sess: Session, src: str) -> None:
    sess.run_stream(io.StringIO(src.strip() + "\n"), print_results=False, stop_on_error=True)


# ---------------------------------------------------------------------------
# 1. Quad variables & quad functions (Lnc, Lnl, Lex, Lexit, '@L, Largv, Lts)
# ---------------------------------------------------------------------------


class TestQuadVarsAndFuncs:
    def test_quote_quad_prompt_and_limits(self) -> None:
        stdin = io.StringIO("hello world\nsecond line\n")
        out = io.StringIO()
        s = Session(io=1, assign="one-char", stdin=stdin, stdout=out)

        # Valid prompt (<= 40 chars), then read clears prompt
        s.execute_line("'@L { 'prompt: '")
        # Duplicate prompt before read raises LimitError
        with pytest.raises(AplLimitError):
            s.execute_line("'@L { 'again: '")
        res = s("'@L")
        assert "".join(res.tolist()) == "hello world"

        # 40-char prompt ok; 41-char prompt raises LimitError
        s.execute_line("'@L { '" + ("x" * 40) + "'")
        res2 = s("'@L")
        assert "".join(res2.tolist()) == "second line"

        with pytest.raises(AplLimitError):
            s.execute_line("'@L { '" + ("x" * 41) + "'")
        with pytest.raises(AplDomainError):
            s.execute_line("'@L { 123")
        with pytest.raises(AplRankError):
            s.execute_line("'@L { 2 2 R 'abcd'")

    def test_lnc_lnl_lex_lexit_and_largv(self) -> None:
        s = Session(io=1, assign="one-char", argv=["prog.apl", "foo", "barbaz"])
        s.let(alpha=1, beta=2)
        _define(
            s,
            """
G z { dbl x
z { 2 X x
G
            """,
        )

        # Lnc: 0=unused, 2=var, 3=func
        assert s("Lnc 'nonexistent'") == 0.0
        assert s("Lnc 'alpha'") == 2.0
        assert s("Lnc 'dbl'") == 3.0

        # Lnl: 2=vars, 3=funcs
        vars_mat = s("Lnl 2")
        assert ["".join(row).strip() for row in vars_mat.tolist()] == ["alpha", "beta"]
        fns_mat = s("Lnl 3")
        assert ["".join(row).strip() for row in fns_mat.tolist()] == ["dbl"]

        # Lex expunges existing names and returns 1/0 vector
        ex_res = s("Lex 3 6 R 'alpha nope  dbl   '")
        np.testing.assert_array_equal(ex_res, [1.0, 0.0, 1.0])
        assert s("Lnc 'alpha'") == 0.0
        assert s("Lnc 'dbl'") == 0.0

        # Largv matrix
        argv_mat = s("Largv")
        assert ["".join(row).strip() for row in argv_mat.tolist()] == ["prog.apl", "foo", "barbaz"]

        # Lts returns 7-element vector
        assert s("R Lts") == 7.0

        # Lexit raises SessionExit with code
        with pytest.raises(SessionExit) as excinfo:
            s.execute_line("Lexit 7")
        assert excinfo.value.code == 7


# ---------------------------------------------------------------------------
# 2. Workspace serialization: )save / )load (JSON + .npz, zero pickle)
# ---------------------------------------------------------------------------


class TestWorkspaceSaveLoad:
    def test_save_and_load_roundtrip_json_npz_no_pickle(self, tmp_path: Path) -> None:
        ws_base = tmp_path / "my_workspace"
        s1 = Session(io=0, ct=1e-10, pp=12, pw=60, assign="one-char")
        s1.let(
            vec=np.array([1.5, -2.5, 3.0]),
            mat=np.arange(6, dtype=np.float64).reshape((2, 3)),
            msg="hello APL",
            ch_scalar="Z",
        )
        # Empty numeric, empty char, and huge zero-size array
        s1.execute_line("empty_n { 2 0 R 0")
        s1.execute_line("empty_c { 3 0 R ''")
        s1.execute_line("huge_zero { 100 100 100 0 100 100 100 R 42")
        s1.execute_line("Llx { 'booted { 1 + 41'")
        _define(
            s1,
            """
G z { tri x
z { 3 X x
G
            """,
        )

        # Save via )save system command
        out1 = io.StringIO()
        s1.env.stdout = out1
        s1.execute_line(f")save {ws_base}")
        saved_file = tmp_path / "my_workspace.napl"
        assert saved_file.exists()

        # Verify archive structure: meta.json + arrays.npz (no pickle!)
        with zipfile.ZipFile(saved_file, "r") as zf:
            assert set(zf.namelist()) == {"meta.json", "arrays.npz"}
            meta = json.loads(zf.read("meta.json").decode("utf-8"))
            assert meta["format"] == "napl-ws"
            assert meta["quad"]["io"] == 0
            assert meta["quad"]["pp"] == 12
            assert meta["quad"]["pw"] == 60
            assert meta["quad"]["lx"] == "booted { 1 + 41"

        # Load into a completely fresh Session with different initial state
        out2 = io.StringIO()
        s2 = Session(io=1, stdout=out2, assign="one-char")
        s2.let(stale=999)
        s2.execute_line(f")load {ws_base}")

        # Stale symbol cleared; quad vars restored; Llx auto-executed!
        assert "stale" not in s2.env.symtab
        assert s2.Qio == 0
        assert s2.Qct == 1e-10
        assert s2.Qpp == 12
        assert s2.Qpw == 60
        assert s2.get("booted") == 42.0

        # Variables & exact shapes/dtypes restored
        np.testing.assert_array_equal(s2.get("vec"), [1.5, -2.5, 3.0])
        np.testing.assert_array_equal(s2.get("mat"), [[0, 1, 2], [3, 4, 5]])
        assert "".join(s2.get("msg").tolist()) == "hello APL"
        assert s2.get("ch_scalar").shape == () and s2.get("ch_scalar").item() == "Z"
        assert s2.get("empty_n").shape == (2, 0) and s2.get("empty_n").dtype == np.float64
        assert s2.get("empty_c").shape == (3, 0) and s2.get("empty_c").dtype == np.dtype("U1")
        assert s2.env.symtab.get("huge_zero").value.shape == (100, 100, 100, 0, 100, 100, 100)

        # TradFunc restored and callable
        assert s2("tri 14") == 42.0


# ---------------------------------------------------------------------------
# 3. SymbolProxy (`v`), Symmetric Python <-> APL Interop, and `)py` Console
# ---------------------------------------------------------------------------


class TestPythonInteropAndPyConsole:
    def test_symbol_proxy_readonly_reads_and_validated_writes(self) -> None:
        s = Session(io=0, assign="one-char")
        s.let(arr=np.array([10, 20, 30]))
        _define(
            s,
            """
G z { a plus b
z { a + b
G
            """,
        )

        # Reading v.arr returns the read-only ndarray directly (no silent mutation!)
        ro = s.v.arr
        assert not ro.flags.writeable
        np.testing.assert_array_equal(ro, [10, 20, 30])
        with pytest.raises(ValueError):
            ro[0] = 999.0
        assert s.get("arr")[0] == 10.0

        # Writing v.x copies, converts dtype, freezes read-only
        src = np.array([1, 2, 3], dtype=np.int32)
        s.v.x = src
        src[0] = -999
        assert s.v["x"][0] == 1.0
        assert not s.v["x"].flags.writeable

        # Calling APL function via v.plus returns fresh writable ndarray
        res = s.v.plus(np.array([1, 2]), np.array([10, 20]))
        assert res.flags.writeable
        np.testing.assert_array_equal(res, [11, 22])

        # Rejects invalid dtype on write
        with pytest.raises(AplDomainError):
            s.v.bad = np.array([1, "a"], dtype=object)

        # Builtin names in APL don't clash with Python builtins because of `v.` namespace
        s.v["sum"] = [1, 2, 3]
        assert sum([10, 20]) == 30
        np.testing.assert_array_equal(s.v.sum, [1, 2, 3])

    def test_symmetric_nested_python_apl_roundtrip(self) -> None:
        """Python -> APL TradFunc -> PyFunc -> APL TradFunc without si corruption."""
        s = Session(io=0, assign="one-char")
        _define(
            s,
            """
G z { leaf x
z { x + 1
G
            """,
        )

        # PyFunc calling back into APL via s.call("leaf", ...)
        s.register("py_mid", lambda x: s.call("leaf", x) * 10.0, valence=1)

        _define(
            s,
            """
G z { top x
z { py_mid x X 2
G
            """,
        )

        # top(3) -> py_mid(6) -> leaf(6) * 10 -> 70
        res = s.call("top", 3)
        assert res == 70.0
        assert len(s.env.frames) == 0

    def test_py_console_top_level_and_exit_return(self) -> None:
        py_script = "\n".join([
            "v.a = np.arange(4)",
            "apl.register('sq_py', lambda x: x ** 2, valence=1)",
            "print(int(v.a.sum()))",
            "exit()",  # must return to APL cleanly without closing stdin or raising SystemExit
            "after_line",
        ]) + "\n"
        stdin = io.StringIO(py_script)
        out = io.StringIO()
        err = io.StringIO()
        s = Session(io=0, stdin=stdin, stdout=out, stderr=err)

        s.execute_line(")py")
        assert not stdin.closed
        assert stdin.readline().strip() == "after_line"
        assert out.getvalue().strip() == "6"
        assert err.getvalue().strip() == ""

        # Back in APL: variables and functions registered inside )py are live!
        np.testing.assert_array_equal(s("sq_py a"), [0, 1, 4, 9])

    def test_py_console_from_suspended_si_with_nested_error_isolation(self) -> None:
        """DESIGN.md Section 7:
        Drop into )py from inside a suspended `si` frame, inspect `apl.si` / `apl.frames` /
        shadowed locals via `v`, trigger an error in `apl.eval(...)` verifying outer `si`
        is untouched, fix the local variable, return to APL, and resume with `} 1`!
        """
        py_script = "\n".join([
            "assert apl.si == ['inner[1]*', 'outer[1]']",
            "assert len(apl.frames) == 2",
            "assert 'g' in apl.frames[-1].saved_bindings",
            "assert float(v.g) == 0.0",
            # Nested error isolation: failing apl.eval inside )py MUST NOT corrupt outer si!
            "try:\n    apl.eval('inner 0')\nexcept Exception as e:\n    print('caught:', type(e).__name__)\n",
            "assert apl.si == ['inner[1]*', 'outer[1]']",
            "assert len(apl.frames) == 2",
            # Fix shadowed local `g` in the suspended frame
            "v.g = 2",
        ]) + "\n"

        out = io.StringIO()
        err = io.StringIO()
        s = Session(io=1, stdin=io.StringIO(py_script), stdout=out, stderr=err, assign="one-char")
        s.let(g=100.0)

        _define(
            s,
            """
G z { inner g
z { 10 % g
z { z + 1
G
G z { outer x
z { 100 + inner x
G
            """,
        )

        # Suspend inside inner[1]*
        with pytest.raises(AplImplicitError):
            s("outer 0")
        assert s.si == ["inner[1]*", "outer[1]"]

        # Drop into )py (exits on EOF of py_script -> returns to suspended APL prompt)
        s.execute_line(")py")
        assert err.getvalue().strip() == "", f"unexpected stderr in )py: {err.getvalue()}"
        assert "caught: AplImplicitError" in out.getvalue()

        # Still at the exact same suspended si, now with g == 2!
        assert s.si == ["inner[1]*", "outer[1]"]
        assert s.get("g") == 2.0

        # Resume execution from line 1 -> unwinds cleanly and restores global g == 100!
        s.execute_line("-> 1")
        assert s.si == []
        assert s.get("g") == 100.0

    def test_py_console_read_through_bare_names_and_v_push(self) -> None:
        """Option 1: bare reads fall through to APL without shadowing Python builtins;
        writes stay Python-local unless exported via `v.name = ...` or `v.push(...)`.
        """
        py_script = "\n".join([
            # Bare reads of APL var `m` and APL tradfn `dbl` work without `v.`!
            "assert not m.flags.writeable",
            "y = dbl(m) + 1",
            # Bare Python builtins (`sum`) win over APL var named `sum` (use `v.sum` for APL's)
            "assert sum([1, 2, 3]) == 6",
            "assert float(v.sum) == 999.0",
            # Loop/scratch vars stay Python-only and do not pollute APL
            "for idx in range(3):\n    scratch = idx * 2\n",
            # Explicit export via v.push("y") and v.push(z=...)
            "v.push('y', z=m * 10)",
            "exit()",
        ]) + "\n"

        out = io.StringIO()
        err = io.StringIO()
        s = Session(io=0, stdin=io.StringIO(py_script), stdout=out, stderr=err, assign="one-char")
        s.let(m=np.array([1, 2, 3]), sum=999.0)
        _define(
            s,
            """
G z { dbl x
z { 2 X x
G
            """,
        )

        s.execute_line(")py")
        assert err.getvalue().strip() == "", f"unexpected stderr: {err.getvalue()}"

        # Exported `y` and `z` are now live in APL; Python scratch vars are NOT!
        np.testing.assert_array_equal(s.get("y"), [3.0, 5.0, 7.0])
        np.testing.assert_array_equal(s.get("z"), [10.0, 20.0, 30.0])
        assert "idx" not in s.env.symtab
        assert "scratch" not in s.env.symtab

    @pytest.mark.parametrize(
        "inputs",
        [
            ["exit()"],
            ["quit()"],
            ["import sys", "sys.exit(0)"],
            [EOFError()],
        ],
    )
    def test_py_console_tty_prints_exitmsg_once(self, inputs: list) -> None:
        """Exiting )py on a TTY prints 'Returning to APL.' exactly once (incl. Python 3.13+)."""
        import code

        orig_interact = code.InteractiveConsole.interact

        def py313_style_interact(self, banner=None, exitmsg=None):
            # Emulate Python 3.13+'s try/finally around exitmsg so this regression
            # test catches double-printing even when run on Python < 3.13.
            try:
                return orig_interact(self, banner=banner, exitmsg="")
            finally:
                if exitmsg is None:
                    self.write(f"now exiting {self.__class__.__name__}...\n")
                elif exitmsg != "":
                    self.write(f"{exitmsg}\n")

        out = io.StringIO()
        err = io.StringIO()
        s = Session(io=0, stdout=out, stderr=err)

        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch("builtins.input", side_effect=inputs),
            patch.object(code.InteractiveConsole, "interact", py313_style_interact),
        ):
            s.execute_line(")py")

        combined = out.getvalue() + err.getvalue()
        assert combined.count("Returning to APL.") == 1

    def test_py_console_persists_globals_across_roundtrips_per_session(self) -> None:
        """Imports, defs, and Python vars persist across )py round-trips, isolated per Session."""
        out = io.StringIO()
        err = io.StringIO()
        s = Session(io=0, stdout=out, stderr=err)
        s.let(a=np.array([1.0, 2.0]))

        # First )py visit: import math, define helper & scratch variable
        s.env.stdin = io.StringIO(
            "import math\n"
            "def scale(x):\n"
            "    return x * factor\n"
            "\n"
            "factor = 10\n"
            "exit()\n"
        )
        s.execute_line(")py")
        assert err.getvalue().strip() == ""

        # Modify APL variable back in APL
        s.execute_line("a <- 3 4")

        # Second )py visit: math, scale, factor persist AND bare `a` sees updated APL value!
        s.env.stdin = io.StringIO(
            "res = scale(a) + math.floor(1.9)\n"
            "v.push('res')\n"
            "exit()\n"
        )
        s.execute_line(")py")
        assert err.getvalue().strip() == ""
        np.testing.assert_array_equal(s.get("res"), [31.0, 41.0])

        # A separate Session has an isolated Python namespace (no shared global state)
        err2 = io.StringIO()
        s2 = Session(io=0, stdin=io.StringIO("print('factor' in globals())\nexit()\n"), stdout=io.StringIO(), stderr=err2)
        s2.execute_line(")py")
        assert err2.getvalue().strip() == ""
        assert s2.env.stdout.getvalue().strip() == "False"

    def test_help_system_command_and_removed_font(self) -> None:
        """`)help` lists aligned subcategories, dispatches each topic, and replaces `)font`."""
        out = io.StringIO()
        s = Session(io=1, stdout=out)

        s.execute_line(")help")
        lines = out.getvalue().strip().splitlines()
        assert lines == [
            ")help font    - APL touchtype font",
            ')help command - ")" system commands',
            ")help circle  - monadic and dyadic O / ○ operations",
            ")help quad    - quad L / ⎕ variables and functions",
        ]
        # Verify '-' is vertically aligned across all index lines
        assert len({ln.index("-") for ln in lines}) == 1

        for topic, expected_substr in [
            ("font", "invert (domino)"),
            ("command", ")help [topic]"),
            ("commands", ")clear"),
            ("circle", "12 O x / `12 O x"),
            ("quad", "Lio / ⎕IO"),
        ]:
            out.seek(0)
            out.truncate(0)
            s.execute_line(f")help {topic}")
            text = out.getvalue()
            assert expected_substr in text
            if topic != "font":
                topic_lines = text.strip().splitlines()
                assert len({ln.index(" - ") for ln in topic_lines}) == 1

        with pytest.raises(AplSyntaxError):
            s.execute_line(")font")
        with pytest.raises(AplSyntaxError):
            s.execute_line(")help nonexistent")

    def test_py_console_pythonstartup_hint_and_startup_helper(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`)py` hints `startup()` until PYTHONSTARTUP runs, then suppresses the hint."""
        startup_file = tmp_path / ".python"
        startup_file.write_text(
            "import math\n"
            "STARTUP_VAL = 123\n"
            "def sq_plus_one(x):\n"
            "    return math.floor(x) ** 2 + 1\n",
            encoding="utf-8",
        )

        # 1. With PYTHONSTARTUP unset: no hint in TTY banner
        monkeypatch.delenv("PYTHONSTARTUP", raising=False)
        err_no_env = io.StringIO()
        s_no_env = Session(io=0, stdout=io.StringIO(), stderr=err_no_env)
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch("builtins.input", side_effect=["exit()"]),
        ):
            s_no_env.execute_line(")py")
        assert "startup()" not in err_no_env.getvalue()

        # 2. With PYTHONSTARTUP set: first TTY entry shows hint; running startup() loads
        #    definitions into py_globals without polluting APL, and second entry omits hint.
        monkeypatch.setenv("PYTHONSTARTUP", str(startup_file))
        out = io.StringIO()
        err = io.StringIO()
        s = Session(io=0, stdout=out, stderr=err)

        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch("builtins.input", side_effect=["startup()", "print(STARTUP_VAL, sq_plus_one(4.9))", "exit()"]),
        ):
            s.execute_line(")py")

        assert f"Type startup() to run {startup_file} (PYTHONSTARTUP)." in err.getvalue()
        assert out.getvalue().strip() == "123 17"
        assert "STARTUP_VAL" not in s.env.symtab
        assert s._py_startup_loaded is True

        # Re-entering )py: hint is gone, and loaded startup symbols persist!
        out2 = io.StringIO()
        err2 = io.StringIO()
        s.env.stdout = out2
        s.env.stderr = err2
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch("builtins.input", side_effect=["print(sq_plus_one(5.2))", "exit()"]),
        ):
            s.execute_line(")py")

        assert "startup()" not in err2.getvalue()
        assert out2.getvalue().strip() == "26"
