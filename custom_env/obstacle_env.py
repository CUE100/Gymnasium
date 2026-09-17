from typing import Optional
import numpy as np
import gymnasium as gym
import pygame


class environment(gym.Env):

    def __init__(self, size: int = 5):
        self.size = size

        self.obstacles = np.array([[3, 4], [2, 1], [3, 3]])

        self._llm_location = np.array([-1, -1], dtype=np.int32)
        self._target_location = np.array([-1, -1], dtype=np.int32)

        self.observation_space = gym.spaces.Dict(
            {
                "target": gym.spaces.Box(0, size - 1, shape=(2,), dtype=int),
                "llm": gym.spaces.Box(0, size - 1, shape=(2,), dtype=int),
            }
        )

        self.action_space = gym.spaces.Discrete(4)
        self._action_to_direction = {
            0: np.array([0, 1]),
            1: np.array([-1, 0]),
            2: np.array([0, -1]),
            3: np.array([1, 0]),
        }

        self.window_size = 512  # pixels
        self.window = None
        self.clock = None

    def _get_obs(self):
        return {"llm": self._llm_location, "target": self._target_location}

    def _get_info(self):
        return {
            "distance": np.linalg.norm(
                self._llm_location - self._target_location, ord=1
            )
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self._llm_location = self.np_random.integers(
            0, self.size, size=2, dtype=int)

        self._target_location = self._llm_location
        while np.array_equal(self._target_location, self._llm_location):
            self._target_location = self.np_random.integers(
                0, self.size, size=2, dtype=int)

        observation = self._get_obs()
        info = self._get_info()
        return observation, info

    def step(self, action):
        direction = self._action_to_direction[action]

        new_position = np.clip(self._llm_location +
                               direction, 0, self.size - 1)

        is_obstacle = any(np.array_equal(new_position, obs)
                          for obs in self.obstacles)

        if is_obstacle:
            new_position = self._llm_location  # blocked — stay put
        self._llm_location = new_position       # actually update position

        terminated = np.array_equal(self._llm_location, self._target_location)
        truncated = False
        reward = 1 if terminated else 0

        observation = self._get_obs()
        info = self._get_info()
        return observation, reward, terminated, truncated, info

    def render(self):
        if self.window is None:
            pygame.init()
            self.window = pygame.display.set_mode(
                (self.window_size, self.window_size))
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((255, 255, 255))  # white background
        cell_size = self.window_size / self.size

        # Draw target (red square)
        pygame.draw.rect(
    canvas, (255, 0, 0),
    pygame.Rect(
        (cell_size * self._target_location[0], cell_size * self._target_location[1]),
        (cell_size, cell_size)
    )
)
        

    # Draw agent (blue circle)
        pygame.draw.circle(
            canvas, (0, 0, 255),
            (self._llm_location + 0.5) * cell_size, cell_size / 3
        )

    # Draw obstacles (black squares), if you added them
        for obs in self.obstacles:
            pygame.draw.rect(
                canvas, (0, 0, 0),
                pygame.Rect(cell_size * obs, (cell_size, cell_size))
            )

        self.window.blit(canvas, canvas.get_rect())
        pygame.event.pump()
        pygame.display.update()
        self.clock.tick(1)


gym.register(
    id="gymnasium_env/environment-v0",
    entry_point=environment,
    max_episode_steps=300,
)

env = gym.make("gymnasium_env/environment-v0", size=5)
obs, info = env.reset()
print(obs)


for _ in range(50):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    env.render()
    if terminated or truncated:
        obs, info = env.reset()
