import gymnasium as gym
import numpy as np


class RandomActionWrapper(gym.Wrapper):
    """With probability `eps`, take a random action instead of the policy's action."""

    def __init__(self, env, eps=0.1):
        super().__init__(env)
        self.eps = eps

    def step(self, action):
        if np.random.rand() < self.eps:
            action = self.env.action_space.sample()
        return self.env.step(action)


def make_environment(env_name: str, noise_level: float = 0.0):
    """Create a Gymnasium environment and return it."""
    env = gym.make(env_name)
    env = RandomActionWrapper(env, eps=noise_level)

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n
    environment_spec = {
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "obs_space": env.observation_space,
        "act_space": env.action_space,
    }
    return env, environment_spec
