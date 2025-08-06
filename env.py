import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
import mujoco.viewer

class CustomCheetahEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, render_mode=None):
        super(CustomCheetahEnv, self).__init__()
        
        # Load the MuJoCo model
        self.model = mujoco.MjModel.from_xml_path("dog.xml")
        self.data = mujoco.MjData(self.model)
        
        # Define action and observation space
        self.action_space = spaces.Box(low=-1, high=1, shape=(6,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(17,), dtype=np.float32)
        
        # Set up rendering
        self.render_mode = render_mode
        if self.render_mode == "human":
            self.viewer = mujoco.viewer.launch(self.model, self.data)
        else:
            self.viewer = None
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        return self.data.qpos.flat[:17], {}
    
    def step(self, action):
        self.data.ctrl[:] = action
        mujoco.mj_step(self.model, self.data)
        
        obs = self.data.qpos.flat[:17]
        reward = 0  # Define your reward function
        done = False  # Define your termination condition
        info = {}
        
        if self.render_mode == "human":
            self.viewer.sync()
        
        return obs, reward, done, False, info
    
    def render(self):
        if self.render_mode == "rgb_array":
            return self.data.render()
    
    def close(self):
        if self.viewer is not None:
            self.viewer.close()

# Register the custom environment
gym.register(
    id='CustomCheetah-v0',
    entry_point='__main__:CustomCheetahEnv',
    max_episode_steps=1000,
)

# Use the custom environment
env = gym.make('CustomCheetah-v0', render_mode="human")

