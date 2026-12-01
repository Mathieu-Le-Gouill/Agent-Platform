from datetime import UTC, datetime, timedelta

from agent_platform.core.clock import Clock, SystemClock


class TestSystemClock:
    def test_now_is_timezone_aware_utc(self):
        now = SystemClock().now()

        assert now.tzinfo is not None
        assert now.utcoffset() == timedelta(0)

    def test_now_reads_the_current_time(self):
        before = datetime.now(UTC)
        now = SystemClock().now()
        after = datetime.now(UTC)

        assert before <= now <= after

    def test_satisfies_clock_protocol(self):
        clock: Clock = SystemClock()

        assert isinstance(clock.now(), datetime)
