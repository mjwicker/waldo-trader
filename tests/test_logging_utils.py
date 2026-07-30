"""Tests for WaldoTraderLogger in logging_utils.py."""

import pytest
from logging_utils import WaldoTraderLogger


class TestWaldoTraderLoggerArgsForwarding:
    """Verify that WaldoTraderLogger accepts *args like stdlib logging.Logger."""

    @pytest.fixture
    def logger(self):
        """Create a logger with a StringIO-backed handler to capture output."""
        import io
        import logging

        logger = WaldoTraderLogger("test", level="DEBUG")
        # Replace any existing handlers with a StringIO-backed one
        for h in list(logger._logger.handlers):
            logger._logger.removeHandler(h)
        buf = io.StringIO()
        handler = logging.StreamHandler(buf)
        handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        logger._logger.addHandler(handler)
        return logger, buf

    def test_debug_accepts_args(self, logger):
        waldo_logger, buf = logger
        # This should NOT raise TypeError
        waldo_logger.debug("hello %s %s", "world", 42)
        output = buf.getvalue()
        assert "hello world 42" in output

    def test_info_accepts_args(self, logger):
        waldo_logger, buf = logger
        waldo_logger.info("info %s %s", "foo", 99)
        output = buf.getvalue()
        assert "info foo 99" in output

    def test_warn_accepts_args(self, logger):
        waldo_logger, buf = logger
        waldo_logger.warn("warn %s %s", "bar", 7)
        output = buf.getvalue()
        assert "warn bar 7" in output

    def test_warning_alias_matches_warn(self, logger):
        """warning() must exist and behave identically to warn() — a linter or

        future contributor assuming the stdlib logging.Logger name ("warning")
        instead of this class's own name ("warn") must not hit an
        AttributeError. See T-TRADER-ENTRY-1 cycle notes: an unscoped ruff
        auto-fix pass once silently renamed a warn() call to warning(),
        which would have crashed since this alias didn't exist yet.
        """
        waldo_logger, buf = logger
        waldo_logger.warning("warning %s %s", "qux", 5)
        output = buf.getvalue()
        assert "warning qux 5" in output

    def test_error_accepts_args(self, logger):
        waldo_logger, buf = logger
        waldo_logger.error("error %s %s", "baz", 3)
        output = buf.getvalue()
        assert "error baz 3" in output

    def test_single_arg_still_works(self, logger):
        """Backward compatibility: single message still works."""
        waldo_logger, buf = logger
        waldo_logger.debug("plain message")
        output = buf.getvalue()
        assert "plain message" in output
