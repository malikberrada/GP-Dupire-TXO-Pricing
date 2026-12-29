"""Measure engine calls, transfer volumes and host-side elapsed time."""

from common import dump, time
import collections


class Counter:
    def __init__(self):
        self.n = collections.Counter()
        self.seconds = collections.Counter()
        self.input_bytes = collections.Counter()
        self.output_bytes = collections.Counter()

    def start(self):
        from better_dupire.engine import Engine

        self.old = Engine._go

        def measured(engine, name, counts, arrays, shape):
            then = time.perf_counter()
            result = self.old(engine, name, counts, arrays, shape)
            code = engine.device + "_" + name
            self.n[code] += 1
            self.seconds[code] += time.perf_counter() - then
            self.input_bytes[code] += sum(a.nbytes for a in arrays)
            self.output_bytes[code] += result.nbytes
            return result

        Engine._go = measured

    def save(self, p):
        from better_dupire.engine import Engine

        Engine._go = self.old
        dump(
            p,
            dict(
                count=self.n,
                host_seconds=self.seconds,
                in_bytes=self.input_bytes,
                out_bytes=self.output_bytes,
            ),
        )
