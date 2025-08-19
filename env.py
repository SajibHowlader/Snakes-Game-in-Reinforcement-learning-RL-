import pygame
import numpy as np
import gymnasium as gym
from gymnasium import spaces

class ContinuousMazeEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, render_mode="human"):
        super().__init__()
        self.width, self.height = 600, 600
        self.render_mode = render_mode
        self.screen = None
        self.clock = None

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=np.array([0,0],dtype=np.float32),
            high=np.array([1,1],dtype=np.float32),
            dtype=np.float32
        )

        self.step_size = 0.05
        self.gamma     = 0.99  # must match DQN

        # geometry (unchanged)
        self.walls = [(0.3,0.9,0.7,1.0),(0.3,0.0,0.7,0.1)]
        self.danger_zones = [(0.4,0.85,0.6,0.9),(0.4,0.1,0.6,0.15),(0.45,0.48,0.55,0.52)]
        self.goal_pos    = np.array([0.9,0.5],dtype=np.float32)
        self.goal_radius = 0.05

    def reset(self, **kwargs):
        self.agent_pos = np.array([0.1,0.5],dtype=np.float32)
        return self.agent_pos.copy(), {}

    def step(self, action):
        old_pos = self.agent_pos.copy()
        old_pot = -np.linalg.norm(old_pos - self.goal_pos)

        delta = np.zeros(2,dtype=np.float32)
        if action==0: delta[1]= self.step_size
        if action==1: delta[1]=-self.step_size
        if action==2: delta[0]=-self.step_size
        if action==3: delta[0]= self.step_size

        new_pos = np.clip(old_pos + delta,0,1)
        collided=False
        for x0,y0,x1,y1 in self.walls:
            if x0<=new_pos[0]<=x1 and y0<=new_pos[1]<=y1:
                collided=True; break

        if collided:
            reward = -0.1
            self.agent_pos = old_pos
        else:
            reward = -0.001
            self.agent_pos = new_pos

        # forward‐push reward
        to_goal = self.goal_pos - old_pos
        dist   = np.linalg.norm(to_goal)
        if dist>0:
            dir_unit = to_goal/dist
            move     = self.agent_pos-old_pos
            reward  += np.dot(move,dir_unit)*0.1

        # potential shaping
        new_pot = -np.linalg.norm(self.agent_pos-self.goal_pos)
        reward += self.gamma*new_pot - old_pot

        done=False
        # danger zones
        for x0,y0,x1,y1 in self.danger_zones:
            if x0<=self.agent_pos[0]<=x1 and y0<=self.agent_pos[1]<=y1:
                reward -=10; done=True; break

        # goal
        if np.linalg.norm(self.agent_pos-self.goal_pos)<=self.goal_radius:
            reward +=10; done=True

        return self.agent_pos.copy(), reward, done, False, {}

    def render(self):
        if self.render_mode!="human": return
        if self.screen is None:
            pygame.init()
            self.screen=pygame.display.set_mode((self.width,self.height))
            pygame.display.set_caption("Continuous Maze")
            self.clock=pygame.time.Clock()

        for e in pygame.event.get():
            if e.type==pygame.QUIT: self.close()

        self.screen.fill((255,255,255))
        # walls
        for x0,y0,x1,y1 in self.walls:
            rect=pygame.Rect(x0*self.width,(1-y1)*self.height,(x1-x0)*self.width,(y1-y0)*self.height)
            pygame.draw.rect(self.screen,(80,80,80),rect)
        # danger
        for x0,y0,x1,y1 in self.danger_zones:
            rect=pygame.Rect(x0*self.width,(1-y1)*self.height,(x1-x0)*self.width,(y1-y0)*self.height)
            pygame.draw.rect(self.screen,(255,100,100),rect)
        # goal
        gx,gy=int(self.goal_pos[0]*self.width),int((1-self.goal_pos[1])*self.height)
        pygame.draw.circle(self.screen,(0,255,0),(gx,gy),int(self.goal_radius*self.width))
        # agent
        ax,ay=int(self.agent_pos[0]*self.width),int((1-self.agent_pos[1])*self.height)
        pygame.draw.circle(self.screen,(0,0,255),(ax,ay),10)

        pygame.display.flip()
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.screen:
            pygame.quit(); self.screen=None
