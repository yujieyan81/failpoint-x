"""Headless camera and proprioception inputs for the recovery policy."""
import math
import numpy as np

CAMERAS = ("agentview", "robot0_eye_in_hand")
SIZE = 256


def make_env(bddl, horizon, seed):
    from libero.libero.envs import OffScreenRenderEnv
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), horizon=horizon, control_freq=20,
                             use_camera_obs=False, camera_names=list(CAMERAS),
                             camera_widths=[SIZE, SIZE], camera_heights=[SIZE, SIZE])
    env.seed(seed)
    env.reset()
    return env


def camera_observations(env, observation):
    keys = [name + "_image" for name in CAMERAS]
    if all(key in observation for key in keys):
        return observation
    images = dict(observation)
    for name, key in zip(CAMERAS, keys):
        images[key] = np.asarray(env.env.sim.render(camera_name=name, width=SIZE, height=SIZE),
                                 dtype=np.uint8)
    return images


def axis_angle(xyzw):
    quat = np.asarray(xyzw, dtype=np.float64)
    if quat.shape != (4,):
        raise ValueError("Expected a four-element xyzw quaternion")
    w = float(np.clip(quat[3], -1.0, 1.0))
    sine = math.sqrt(max(0.0, 1.0 - w * w))
    if not sine:
        return np.zeros(3)
    return quat[:3] * (2.0 * math.acos(w) / sine)
