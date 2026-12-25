from hypothesis import settings

# The time per example depends on the machine, so a limit would fail at random.
settings.register_profile("trailmix", deadline=None)
settings.load_profile("trailmix")
