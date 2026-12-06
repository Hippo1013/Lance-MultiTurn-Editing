import importlib.util
import io
import pathlib
import unittest

path = pathlib.Path(__file__).resolve().parents[1] / 'scripts/download_quality_judges.py'
spec = importlib.util.spec_from_file_location('judge_download', path)
download = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download)


class RangeReadTests(unittest.TestCase):
    def test_trickling_response_has_a_total_deadline_and_keeps_prefix(self):
        elapsed = [0]

        class Response:
            def read1(self, size):
                elapsed[0] += 1
                return b'x'

            def read(self, size):
                raise AssertionError('Buffered read may wait indefinitely for a full chunk')

        output = io.BytesIO()
        with self.assertRaisesRegex(TimeoutError, 'wall-clock deadline'):
            download.copy_range(Response(), output, 10, 2, clock=lambda: elapsed[0])
        self.assertEqual(output.getvalue(), b'xx')

    def test_small_chunks_complete_the_requested_range(self):
        class Response:
            def read1(self, size):
                return b'ab'[:size]

        output = io.BytesIO()
        self.assertEqual(download.copy_range(Response(), output, 5, 10, clock=lambda: 0), 5)
        self.assertEqual(output.getvalue(), b'ababa')

    def test_early_eof_preserves_downloaded_prefix(self):
        chunks = iter([b'abc', b''])

        class Response:
            def read1(self, size):
                return next(chunks)

        output = io.BytesIO()
        with self.assertRaisesRegex(IOError, 'Early end'):
            download.copy_range(Response(), output, 6, 10, clock=lambda: 0)
        self.assertEqual(output.getvalue(), b'abc')


if __name__ == '__main__':
    unittest.main()
