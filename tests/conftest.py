import pytest

from rb_lantern import MemoryExporter, Tracer


class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def tick(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def memory() -> MemoryExporter:
    return MemoryExporter()


@pytest.fixture
def tracer(memory: MemoryExporter, clock: FakeClock) -> Tracer:
    return Tracer([memory], clock=clock)
