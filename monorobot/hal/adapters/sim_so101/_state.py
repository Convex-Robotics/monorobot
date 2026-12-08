"""The simulated SO-101's state file: the general one in ``monorobot.hal.sim.state``, under its first name.

This name is the same module object, so code that imports or patches it from here reaches the one serve uses.
"""

import sys

from monorobot.hal.sim import state as _state

sys.modules[__name__] = _state
