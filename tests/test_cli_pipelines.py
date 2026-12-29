# Copyright (C) 2026 Greg Johnson
# SPDX-License-Identifier: GPL-2.0-only

"""Tests for Unix shell pipeline features: --in, --lines, --plain, stderr/exit codes, BrokenPipe."""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import pytest

from napl.cli import main


class TestCliPipelines:
    def test_in_nums_vector_matrix_ragged_complex_and_empty(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        # Multi-line single-column with Unix '-' and APL '`' negatives
        monkeypatch.setattr(sys, "stdin", io.StringIO("-5\n2.5\n`1.5\n10\n"))
        assert main(["--in", "nums", "-e", "+/ stdin"]) == 0
        assert capsys.readouterr().out.strip() == "6"

        # Uniform 2D numeric table -> 2D matrix
        monkeypatch.setattr(sys, "stdin", io.StringIO("1 2 3\n4 5 6\n"))
        assert main(["--in", "nums", "-e", "R stdin", "-e", "+-@/ stdin"]) == 0
        assert capsys.readouterr().out.strip().splitlines() == ["2 3", "5 7 9"]

        # Ragged/wrapped stream flattens cleanly to 1D vector
        monkeypatch.setattr(sys, "stdin", io.StringIO("1 2 3\n4 5\n"))
        assert main(["--in", "nums", "-e", "R stdin", "-e", "+/ stdin"]) == 0
        assert capsys.readouterr().out.strip().splitlines() == ["5", "15"]

        # Complex numbers in stdin
        monkeypatch.setattr(sys, "stdin", io.StringIO("1J2\n3J-2\n"))
        assert main(["--in", "nums", "-e", "+/ stdin"]) == 0
        assert capsys.readouterr().out.strip() == "4"

        # Empty stdin -> empty 1D vector
        monkeypatch.setattr(sys, "stdin", io.StringIO("\n   \n"))
        assert main(["--in", "nums", "-e", "R stdin"]) == 0
        assert capsys.readouterr().out.strip() == "0"

        # Invalid number -> stderr + exit 1
        monkeypatch.setattr(sys, "stdin", io.StringIO("1 two 3\n"))
        assert main(["--in", "nums", "-e", "+/ stdin"]) == 1
        out = capsys.readouterr()
        assert out.out == ""
        assert "invalid number" in out.err

        # --in nums works with a script file too
        script = tmp_path / "sum.apl"
        script.write_text("+/ stdin\n", encoding="utf-8")
        monkeypatch.setattr(sys, "stdin", io.StringIO("10 20 30\n"))
        assert main(["--in", "nums", str(script)]) == 0
        assert capsys.readouterr().out.strip() == "60"

        # --in without -e or script -> exit 2
        monkeypatch.setattr(sys, "stdin", io.StringIO("1 2 3\n"))
        assert main(["--in", "nums"]) == 2
        assert "--in requires" in capsys.readouterr().err

    def test_in_text_matrix(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(sys, "stdin", io.StringIO("foo\nhello\n"))
        assert main(["--in", "text", "-e", "R stdin"]) == 0
        assert capsys.readouterr().out.strip() == "2 5"

        monkeypatch.setattr(sys, "stdin", io.StringIO(""))
        assert main(["--in", "text", "-e", "R stdin"]) == 0
        assert capsys.readouterr().out.strip() == "0 0"

    def test_lines_per_line_filter_and_validation(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Includes multi-char, 1-char, and empty line: `line` is always 1D
        monkeypatch.setattr(sys, "stdin", io.StringIO("abc\nx\n\n"))
        assert main(["--lines", "-e", "O@| line"]) == 0
        assert capsys.readouterr().out == "cba\nx\n\n"

        monkeypatch.setattr(sys, "stdin", io.StringIO("abc\nx\n\n"))
        assert main(["-l", "-e", "R line"]) == 0
        assert capsys.readouterr().out.splitlines() == ["3", "1", "0"]

        # --lines without -e -> exit 2
        assert main(["--lines"]) == 2
        assert "--lines requires" in capsys.readouterr().err

    def test_plain_output_ascii_minus_and_no_wrap(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["--plain", "-e", "0 - 1 2 3"]) == 0
        assert capsys.readouterr().out.strip() == "-1 -2 -3"

        # Scientific & complex negatives use ASCII '-'
        assert main(["--plain", "-e", "1e`7", "-e", "`3J`4"]) == 0
        assert capsys.readouterr().out.strip().splitlines() == ["1e-7", "-3J-4"]

        # Long 1D vector does not wrap at 72 cols
        assert main(["--plain", "-e", "I 40"]) == 0
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 1
        assert lines[0].startswith("1 2 3 ") and lines[0].endswith(" 39 40")

        # Literal backticks inside character strings are preserved untouched
        assert main(["--plain", "-e", "'a`b'"]) == 0
        assert capsys.readouterr().out.strip() == "a`b"

    def test_script_and_piped_stream_errors_go_to_stderr_with_nonzero_exit(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        # Script file error -> stderr, stops before second line, exit 1
        bad = tmp_path / "bad.apl"
        bad.write_text("1 % 0\n2 + 2\n", encoding="utf-8")
        assert main([str(bad)]) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "Implicit Error" in captured.err

        # Piped stdin script error -> stderr, stops before second line, exit 1
        monkeypatch.setattr(sys, "stdin", io.StringIO("1 % 0\n2 + 2\n"))
        assert main([]) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "Implicit Error" in captured.err

    def test_broken_pipe_exits_cleanly_without_traceback(self) -> None:
        p1 = subprocess.Popen(
            [sys.executable, "-m", "napl", "-e", "2000 1 R I 2000"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert p1.stdout is not None and p1.stderr is not None
        first_line = p1.stdout.readline()
        p1.stdout.close()
        err = p1.stderr.read()
        p1.stderr.close()
        p1.wait(timeout=5)
        assert first_line.strip() == "1"
        assert "Traceback" not in err
        assert "BrokenPipeError" not in err
