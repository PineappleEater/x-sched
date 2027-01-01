"""Things that happen in another thread or process."""
import time


def wait_until(true, seconds=30.0, every=0.05, instead=lambda: ""):
    """Ask `true()` until the answer is yes, and return that answer. If it takes too long the test fails and shows `instead()`."""
    end = time.monotonic() + seconds
    while not (answer := true()):
        if time.monotonic() > end:
            raise AssertionError(f"this did not happen within {seconds:g} s. Instead: {instead() or answer}")
        time.sleep(every)
    return answer
