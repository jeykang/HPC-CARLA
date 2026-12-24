"""Output of the programs whose results must not depend on their log (stdlib only)."""


class LogStream:
    """Standard output or error that drops what a full log disk does not take.

    print() raises an OSError then. In the evaluator that would be recorded as a crash
    of the agent or the simulator, in the scheduler it would keep an outcome out of the
    queue, and at the end it would turn the exit status into Python's 120.
    """

    def __init__(self, stream):
        self._stream = stream

    def write(self, text):
        try:
            return self._stream.write(text)
        except OSError:
            return len(text)

    def flush(self):
        try:
            self._stream.flush()
        except OSError:
            pass

    def __getattr__(self, name):
        return getattr(self._stream, name)
