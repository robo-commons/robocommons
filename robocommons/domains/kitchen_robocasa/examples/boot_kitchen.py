"""Headless RoboCasa Kitchen boot, read by the descriptor crawl; not imported at runtime.

The domain manifest lists this directory in ``framework_example_roots``, so
the crawl's construction-recipe discovery finds a direct ``Kitchen(...)``
call here. RoboCasa's own demos boot through ``robosuite.make(**kwargs)``,
which that discovery cannot read. The direct constructor is equivalent:
``robosuite.make("Kitchen", ...)`` looks the class up in ``REGISTERED_ENVS``
and calls it.

Kitchen builds its model on ``reset()``, so ``env.sim`` is None until the
reset below. Seeding happens only at construction (there is no
``env.seed()``).
"""
import robocasa  # noqa: F401 — import registers Kitchen in REGISTERED_ENVS
from robocasa.environments.kitchen.kitchen import Kitchen
from robosuite.controllers import load_composite_controller_config


def boot():
    env = Kitchen(
        robots="PandaOmron",
        controller_configs=load_composite_controller_config(
            controller=None, robot="PandaOmron"),
        layout_ids=[1],
        style_ids=[1],
        seed=0,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        ignore_done=True,
        control_freq=20,
        randomize_cameras=False,
    )
    env.reset()
    return env


if __name__ == "__main__":
    e = boot()
    assert e.sim is not None and e.sim.model._model.nbody > 1
    print("boot OK:", e.sim.model._model.nbody, "bodies")
