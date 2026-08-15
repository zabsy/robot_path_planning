import gymnasium as gym
import numpy as np
import pygame
from gymnasium import spaces


WIDTH = 600
HEIGHT = 600
ROBOT_SIZE = 20
GOAL_SIZE = 40
CELL = 20

# Kept small so the returns stay in a range the network can fit
REWARD_GOAL = 10.0
REWARD_STEP = -0.01
REWARD_WALL = -0.05




class RobotEnv(gym.Env):

    metadata = {"render_modes": ["human"], "render_fps": 30}

   
    ACTIONS = [
        (0, -CELL),
        (0, +CELL),
        (-CELL, 0),
        (+CELL, 0),
    ]
    ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT"]

    def __init__(self, render_mode=None):
        super().__init__()

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode

        self.WIDTH, self.HEIGHT = WIDTH, HEIGHT
        self.ROBOT_SIZE, self.GOAL_SIZE = ROBOT_SIZE, GOAL_SIZE

        # Algorithms read these to size their networks
        self.action_space = spaces.Discrete(len(self.ACTIONS))

        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.walls = [
            # Borders
            pygame.Rect(0, 0, WIDTH, 20),
            pygame.Rect(0, HEIGHT - 20, WIDTH, 20),
            pygame.Rect(0, 0, 20, HEIGHT),
            pygame.Rect(WIDTH - 20, 0, 20, HEIGHT),

            pygame.Rect((WIDTH // 2) + 140, 200, 40, 400),
            pygame.Rect((WIDTH // 2) - 140, 0, 40, 400),
        ]

        self.start_pos = [40, HEIGHT // 2 + 200]
        self.goal_pos = [WIDTH - 100, HEIGHT // 2 - GOAL_SIZE // 2]

        # Only set up if we actually render
        self.screen = None
        self.font = None
        self.clock = None

        self.robot_pos = list(self.start_pos)
        self.steps = 0

    # What the agent sees, note there's nothing about the walls in here
    def _get_obs(self):
        return np.array([
            self.robot_pos[0] / self.WIDTH,
            self.robot_pos[1] / self.HEIGHT,
            (self.goal_pos[0] - self.robot_pos[0]) / self.WIDTH,
            (self.goal_pos[1] - self.robot_pos[1]) / self.HEIGHT,
        ], dtype=np.float32)

    # Extra stuff for logging, agents shouldn't learn from this
    def _get_info(self):
        return {
            "robot_pos": tuple(self.robot_pos),
            "steps": self.steps,
            "distance_to_goal": float(np.hypot(
                self.goal_pos[0] - self.robot_pos[0],
                self.goal_pos[1] - self.robot_pos[1],
            )),
        }

    # Check collision with wall
    def _hits_wall(self, pos):
        rect = pygame.Rect(pos[0], pos[1], self.ROBOT_SIZE, self.ROBOT_SIZE)
        return any(rect.colliderect(w) for w in self.walls)

    def reset(self, seed=None, options=None):
        # Sets up self.np_random for us
        super().reset(seed=seed)

        self.robot_pos = list(self.start_pos)
        self.steps = 0

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), self._get_info()

    def step(self, action):
        assert self.action_space.contains(action), f"invalid action: {action!r}"

        dx, dy = self.ACTIONS[int(action)]
        candidate = [self.robot_pos[0] + dx, self.robot_pos[1] + dy]

        # Walls block the move, they don't end the episode
        hit_wall = self._hits_wall(candidate)
        if not hit_wall:
            self.robot_pos = candidate

        self.steps += 1

        robot_rect = pygame.Rect(*self.robot_pos, self.ROBOT_SIZE, self.ROBOT_SIZE)
        goal_rect = pygame.Rect(*self.goal_pos, self.GOAL_SIZE, self.GOAL_SIZE)

        # Reached the goal, so the episode is genuinely over
        terminated = bool(robot_rect.colliderect(goal_rect))

        reward = REWARD_STEP
        if hit_wall:
            reward += REWARD_WALL
        if terminated:
            reward += REWARD_GOAL

        info = self._get_info()
        info["hit_wall"] = hit_wall

        if self.render_mode == "human":
            self.render()

        # truncated is always False, the TimeLimit wrapper handles that one
        return self._get_obs(), float(reward), terminated, False, info

    def render(self, overlay=None):
        if self.render_mode is None:
            return

        # First call builds the window
        if self.screen is None:
            pygame.init()
            pygame.font.init()
            self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
            pygame.display.set_caption("Robot Navigation")
            self.font = pygame.font.Font(None, 30)
            self.clock = pygame.time.Clock()

        # Keeps the window from going unresponsive
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return

        self.screen.fill((255, 255, 255))

        for wall in self.walls:
            pygame.draw.rect(self.screen, (150, 150, 150), wall)

        # Goal
        pygame.draw.rect(self.screen, (0, 255, 0), (*self.goal_pos, self.GOAL_SIZE, self.GOAL_SIZE))

        # Robot
        pygame.draw.rect(self.screen, (255, 0, 0), (*self.robot_pos, self.ROBOT_SIZE, self.ROBOT_SIZE))

        # Optional lines of text in the corner
        for i, line in enumerate(overlay or []):
            self.screen.blit(self.font.render(line, True, (0, 0, 0)), (10, 10 + i * 26))

        pygame.display.flip()
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
            self.font = None
            self.clock = None
