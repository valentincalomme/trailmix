"""Settings for all tests."""

import os

from hypothesis import settings

# A slow computer is not a bug, so no example has a time limit. In CI the examples are
# the same every time, so that a pull request only fails because of its own changes.
# `just explore` looks further, with new examples each time.
settings.register_profile("default", deadline=None)
settings.register_profile("ci", deadline=None, derandomize=True)
settings.register_profile("explore", deadline=None, max_examples=5000)
settings.load_profile("ci" if "CI" in os.environ else "default")
