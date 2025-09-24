#!/usr/bin/env python3
"""
Simple utility script that runs a while loop for one hour and exits.
Uses time.sleep and a monotonic clock to avoid issues with wall-clock changes.
"""

import time


def run_for_one_hour() -> None:
    """Run a loop for one hour, sleeping between checks, then terminate."""
    duration_seconds = 60 * 60  # one hour
    start_time = time.monotonic()
    end_time = start_time + duration_seconds

    while True:
        now = time.monotonic()
        if now >= end_time:
            break

        remaining = end_time - now
        # Sleep in short intervals to remain responsive to termination
        sleep_interval = remaining if remaining < 1.0 else 1.0
        time.sleep(sleep_interval)


if __name__ == "__main__":
    run_for_one_hour()


