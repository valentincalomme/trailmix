"""Version of the algorithm that decides the output order."""

ALGO_VERSION = 1
"""Identifies the mapping from parameters to output order.

That includes how the order is divided over steps and ranks. Any change to the
output order must increase it. A saved state from another version is refused.
"""
