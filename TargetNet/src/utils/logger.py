"""TargetNet logger setup."""
import sys
import io
from loguru import logger


def setup_logger(cfg: dict):
    """Configure loguru logger from config dict."""
    log_cfg = cfg.get("logging", {})
    level   = log_cfg.get("level", "INFO")
    fmt     = log_cfg.get("format",
                          "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {module} | {message}")

    logger.remove()

    # Wrap stdout in a UTF-8 writer to avoid CP1252 UnicodeEncodeError on Windows
    utf8_stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace') \
        if hasattr(sys.stdout, 'buffer') else sys.stdout
    logger.add(utf8_stdout, level=level, format=fmt, colorize=False)

    try:
        import os
        os.makedirs("outputs/logs", exist_ok=True)
        rotation = log_cfg.get("rotation", "10 MB")
        logger.add(
            "outputs/logs/targetnet_{time}.log",
            level=level,
            format=fmt,
            rotation=rotation,
            compression="zip",
            encoding="utf-8"
        )
    except Exception:
        pass
