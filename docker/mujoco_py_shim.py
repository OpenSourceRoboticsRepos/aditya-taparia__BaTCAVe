"""Minimal stand-in for the legacy ``mujoco_py`` package.

robomimic 0.3.0's robosuite wrapper does ``import mujoco_py`` only to name the
exception type raised by the old simulator (``mujoco_py.builder.MujocoException``).
robosuite 1.4.1 runs on the official ``mujoco`` bindings, so this module just provides
that name; it is installed as ``mujoco_py/__init__.py`` in the Docker image.
"""
import types


class MujocoException(Exception):
    """Placeholder for mujoco_py.builder.MujocoException (never raised)."""


builder = types.SimpleNamespace(MujocoException=MujocoException)
