import pygame
import numpy as np

WIDTH = 600
HEIGHT = 600
ROBOT_SIZE = 20
GOAL_SIZE = 40

class RobotGame:
    def __init__(self):

        pygame.init()


        self.WIDTH = WIDTH
        self.HEIGHT = HEIGHT
        self.ROBOT_SIZE = ROBOT_SIZE
        self.GOAL_SIZE = GOAL_SIZE

        self.WALL_COLOUR = (150, 150, 150)
        self.ROBOT_COLOUR = (255, 0, 0)
        self.GOAL_COLOUR = (0, 255, 0)
        self.BACKGROUND_COLOUR = (255, 255, 255)

        self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        pygame.display.set_caption("Robot Navigation")

        self.walls = [
            # Borders
            pygame.Rect(0, 0, self.WIDTH, 20),  # Top
            pygame.Rect(0, self.HEIGHT - 20, self.WIDTH, 20),  # Bottom
            pygame.Rect(0, 0, 20, self.HEIGHT),  # Left
            pygame.Rect(self.WIDTH - 20, 0, 20, self.HEIGHT),  # Right
            

            pygame.Rect((self.WIDTH // 2) + 140, 200, 40, 400),
            pygame.Rect((self.WIDTH // 2) - 140, 0, 40, 400)
        ]

        self.robot_pos = [40, self.HEIGHT // 2 + 200]
        self.goal_pos = [self.WIDTH - 100, self.HEIGHT // 2 - self.GOAL_SIZE // 2]
        

        self.actions = ['UP', 'DOWN', 'LEFT', 'RIGHT']
        # Map action names to directions
        self.action_to_dir = {
            'UP': (0, -20),
            'DOWN': (0, 20),
            'LEFT': (-20, 0),
            'RIGHT': (20, 0)
        }

        self.reset()

    def reset(self):
        # Reset to initial state
        self.robot_pos = [40, self.HEIGHT // 2 + 200]
        self.goal_pos = [self.WIDTH - 100, self.HEIGHT // 2 - self.GOAL_SIZE // 2]

        return self.get_state()
    
    def get_state(self):
        # State of environemnt
        # Normalize the state to values between -1 and 1 for training
        state = np.array([

            self.robot_pos[0] / self.WIDTH, # x
            self.robot_pos[1] / self.HEIGHT, # y
            (self.goal_pos[0] - self.robot_pos[0]) / self.WIDTH, # x distance to goal
            (self.goal_pos[1] - self.robot_pos[1]) / self.HEIGHT # y distance to goal

        ])

        return state
    
    def check_wall_collision(self, pos):
        # Check collision with wall
        robot_left = pos[0]
        robot_right = pos[0] + self.ROBOT_SIZE
        robot_top = pos[1]
        robot_bottom = pos[1] + self.ROBOT_SIZE

        for wall in self.walls:

            wall_left = wall.x
            wall_right = wall.x + wall.width
            wall_top = wall.y
            wall_bottom = wall.y + wall.height


            # Check overlap on either side
            # If there is both x and y overlap, there is a collision

            x_overlap = (robot_left < wall_right) and (robot_right > wall_left)
            y_overlap = (robot_top < wall_bottom) and (robot_bottom > wall_top)

            if x_overlap and y_overlap:
                return True
            
        return False
    
    def step(self, action):
        # Take step in environment
        dx, dy = self.action_to_dir[action]

        new_pos = [self.robot_pos[0] + dx, self.robot_pos[1] + dy]


        if not self.check_wall_collision(new_pos):
            self.robot_pos = new_pos

        robot_rect = pygame.Rect(self.robot_pos[0], self.robot_pos[1], self.ROBOT_SIZE, self.ROBOT_SIZE)


        # Check if reached goal
        goal_rect = pygame.Rect(self.goal_pos[0], self.goal_pos[1], self.GOAL_SIZE, self.GOAL_SIZE)

        done = robot_rect.colliderect(goal_rect)

        return (self.get_state(), done)
    
    def render(self):
        # Render the current state of the game

        self.screen.fill(self.BACKGROUND_COLOUR)

        for wall in self.walls:
            pygame.draw.rect(self.screen, self.WALL_COLOUR, wall)

        # Goal
        pygame.draw.rect(self.screen, self.GOAL_COLOUR, (self.goal_pos[0], self.goal_pos[1], self.GOAL_SIZE, self.GOAL_SIZE))

        # Robot
        pygame.draw.rect(self.screen, self.ROBOT_COLOUR, (self.robot_pos[0], self.robot_pos[1], self.ROBOT_SIZE, self.ROBOT_SIZE))

        # Update
        pygame.display.flip()

    def close(self):
        pygame.quit()


# Run the player controlled version of the game
def run_player_game():
    game = RobotGame()

    running = True
    clock = pygame.time.Clock()

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
               if event.key == pygame.K_UP:
                   state, done = game.step('UP')
               elif event.key == pygame.K_DOWN:
                   state, done = game.step('DOWN')
               elif event.key == pygame.K_LEFT:
                   state, done = game.step('LEFT')
               elif event.key == pygame.K_RIGHT:
                   state, done = game.step('RIGHT')
               
               if done:
                   print("Robot reached goal")
                   game.reset()
        game.render()
        clock.tick(30)

    game.close()
