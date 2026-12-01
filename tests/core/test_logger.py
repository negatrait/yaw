import inspect
import logging
import os
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, cast, override

from yaw.core.logger import FIFOLineRotatingHandler, configure_logging, get_logger


class _RecursiveRepr:
    @override
    def __str__(self) -> str:
        return str(self)


class LoggerTests(unittest.TestCase):
    def test_fifo_line_rotating_handler_caps_file_at_max_lines(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_path = Path(tmp_dir) / "test.log"
            handler = FIFOLineRotatingHandler(log_path, max_lines=5)
            logger = logging.getLogger("test_fifo")
            logger.setLevel(logging.INFO)
            logger.addHandler(handler)

            for i in range(12):
                logger.info("Message %d", i)

            handler.flush()
            lines = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 5)
            self.assertEqual(lines, [f"Message {i}" for i in range(7, 12)])
            logger.removeHandler(handler)
            handler.close()

    def test_fifo_handler_reloads_existing_file_and_retains_fifo(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_path = Path(tmp_dir) / "existing.log"
            log_path.write_text("Old 1\nOld 2\nOld 3\nOld 4\nOld 5\n", encoding="utf-8")

            handler = FIFOLineRotatingHandler(log_path, max_lines=4)
            logger = logging.getLogger("test_existing")
            logger.setLevel(logging.INFO)
            logger.addHandler(handler)

            logger.info("New 1")
            handler.flush()

            lines = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 4)
            self.assertEqual(lines, ["Old 3", "Old 4", "Old 5", "New 1"])
            logger.removeHandler(handler)
            handler.close()

    def test_configure_logging_quiets_noisy_loggers_and_sets_tqdm(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_path = Path(tmp_dir) / "run.log"
            handlers = configure_logging(log_file=log_path, max_lines=500)
            self.assertEqual(os.environ.get("TQDM_DISABLE"), "1")
            for name in ("httpx", "httpcore", "openai", "urllib3"):
                self.assertEqual(logging.getLogger(name).level, logging.WARNING)
            self.assertEqual(len(handlers), 2)
            self.assertIsInstance(handlers[1], FIFOLineRotatingHandler)

    def test_fifo_handler_buffers_writes_until_flush_interval_or_error(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_path = Path(tmp_dir) / "buffered.log"
            handler = FIFOLineRotatingHandler(log_path, max_lines=50, flush_interval=5)
            logger = logging.getLogger("test_buffered_fifo")
            logger.setLevel(logging.INFO)
            logger.addHandler(handler)

            # 3 INFO messages (< flush_interval=5) remain buffered in memory without disk write
            for i in range(3):
                logger.info("Buffered %d", i)
            self.assertFalse(log_path.exists())

            # 2 more INFO messages reach flush_interval=5 and trigger a single disk flush
            logger.info("Buffered 3")
            logger.info("Buffered 4")
            self.assertTrue(log_path.exists())
            self.assertEqual(len(log_path.read_text(encoding="utf-8").splitlines()), 5)

            # ERROR message flushes immediately even before flush_interval
            logger.error("Immediate error")
            self.assertEqual(len(log_path.read_text(encoding="utf-8").splitlines()), 6)

            logger.removeHandler(handler)
            handler.close()

    def test_configure_logging_treats_level_named_path_as_file_without_shim(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            info_path = tmp_path / "info"
            prev_cwd = Path.cwd()
            handlers: list[logging.Handler] = []
            try:
                handlers = configure_logging(info_path)
                self.assertEqual(len(handlers), 2)
                self.assertIsInstance(handlers[1], FIFOLineRotatingHandler)
                assert isinstance(handlers[1], FIFOLineRotatingHandler)
                self.assertEqual(handlers[1].filename, info_path)
                self.assertEqual(logging.getLogger().level, logging.INFO)
                logging.getLogger("yaw.test_info_path").info("wrote info file")
                handlers[1].flush()
                self.assertIn("wrote info file", info_path.read_text(encoding="utf-8"))
                for h in handlers:
                    h.close()
                handlers.clear()

                os.chdir(tmp_path)
                handlers = configure_logging("error")
                self.assertEqual(len(handlers), 2)
                self.assertIsInstance(handlers[1], FIFOLineRotatingHandler)
                assert isinstance(handlers[1], FIFOLineRotatingHandler)
                self.assertEqual(handlers[1].filename, Path("error"))
                self.assertEqual(logging.getLogger().level, logging.INFO)
                logging.getLogger("yaw.test_error_path").info("wrote error file")
                handlers[1].flush()
                self.assertIn("wrote error file", (tmp_path / "error").read_text(encoding="utf-8"))

                self.assertNotIn("log_file_path", inspect.signature(configure_logging).parameters)
                with self.assertRaises(TypeError):
                    cast(Any, configure_logging)(log_file_path=tmp_path / "unused.log")
            finally:
                os.chdir(prev_cwd)
                for h in handlers:
                    h.close()
                logging.basicConfig(handlers=[], force=True)

    def test_get_logger_close_flush_and_recursion_error_propagation(self):
        self.assertEqual(get_logger().name, "yaw")
        self.assertEqual(get_logger("yaw.sub").name, "yaw.sub")

        with tempfile.TemporaryDirectory() as tmp_dir:
            log_path = Path(tmp_dir) / "close_flush.log"
            handler = FIFOLineRotatingHandler(log_path, max_lines=10, flush_interval=5)
            handler.emit(logging.LogRecord("yaw.test", logging.INFO, __file__, 1, "Pending line", (), None))
            self.assertFalse(log_path.exists())
            handler.close()
            self.assertEqual(log_path.read_text(encoding="utf-8"), "Pending line\n")

            rec_handler = FIFOLineRotatingHandler(Path(tmp_dir) / "rec.log")
            try:
                rec_record = logging.LogRecord("yaw.test", logging.INFO, __file__, 2, "%s", (_RecursiveRepr(),), None)
                with self.assertRaises(RecursionError):
                    rec_handler.emit(rec_record)
            finally:
                rec_handler.close()

    def test_fifo_handler_concurrent_emit_and_flush_is_thread_safe_and_leaves_no_tmp(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            log_path = tmp_path / "concurrent.log"
            handler = FIFOLineRotatingHandler(log_path, max_lines=50, flush_interval=5)
            errors: list[BaseException] = []
            stop = threading.Event()

            def _emitter(tid: int) -> None:
                try:
                    for i in range(60):
                        rec = logging.LogRecord(
                            "yaw.concurrent", logging.INFO, __file__, i, f"t{tid}-msg-{i}", (), None
                        )
                        handler.emit(rec)
                except (RuntimeError, OSError) as exc:
                    errors.append(exc)

            def _flusher() -> None:
                try:
                    while not stop.is_set():
                        handler.flush()
                except (RuntimeError, OSError) as exc:
                    errors.append(exc)

            flushers = [threading.Thread(target=_flusher) for _ in range(2)]
            emitters = [threading.Thread(target=_emitter, args=(tid,)) for tid in range(4)]
            for t in flushers:
                t.start()
            for t in emitters:
                t.start()
            for t in emitters:
                t.join(timeout=10.0)
            stop.set()
            for t in flushers:
                t.join(timeout=5.0)
            handler.close()

            self.assertEqual(errors, [])
            lines = log_path.read_text(encoding="utf-8").splitlines()
            self.assertGreater(len(lines), 0)
            self.assertLessEqual(len(lines), 50)
            self.assertEqual(list(tmp_path.glob(".*")), [])
            self.assertEqual(list(tmp_path.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
