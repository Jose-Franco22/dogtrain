import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
import numpy as np
import mujoco
from mujoco import viewer
import matplotlib.pyplot as plt 


class CustomCheetahEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, render_mode=None):
        super(CustomCheetahEnv, self).__init__()
        
        
        self.model = mujoco.MjModel.from_xml_path("dog.xml")
        self.data = mujoco.MjData(self.model)
        
        
        self.action_space = spaces.Box(low=0, high=1, shape=(12,), dtype=np.float32)  
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(18,), dtype=np.float32)  
        self.step_count = 0 

       
        self.render_mode = render_mode
        if self.render_mode == "human":
           
            self.viewer = viewer.launch_passive(self.model, self.data)
        else:
            self.viewer = None
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        
        
        obs = np.concatenate([self.data.qpos.flat[:9], self.data.qvel.flat[:9]]).astype(np.float32)  
        return obs, {}
    
    def step(self, action):
        
        self.data.ctrl[:] = action  
        
        mujoco.mj_step(self.model, self.data)
        
        obs = np.concatenate([self.data.qpos.flat[:9], self.data.qvel.flat[:9]]).astype(np.float32)  
        
        
        reward = self.data.qpos[0] * 10  

        done = False

        if self.data.geom("head").xpos[2] < 0.5 or self.data.qpos[0] < -.5:  
            done = True
            reward -= 20  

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


gym.register(
    id='CustomCheetah-v0',
    entry_point='__main__:CustomCheetahEnv',
    max_episode_steps=1000,
)


gym.pprint_registry()


env_id = 'CustomCheetah-v0'
env = CustomCheetahEnv(render_mode="human")


model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./ppo_cheetah_tensorboard/")


rootx_positions = []
timesteps = []


for timestep in range(10):
    model.learn(total_timesteps=1, log_interval=10, reset_num_timesteps=False)
    

    obs, _ = env.reset()
    action, _states = model.predict(obs)
    obs, rewards, dones, _, info = env.step(action)
    

    rootx_positions.append(env.data.qpos[0])
    timesteps.append(timestep)
    print(f"Timestep: {timestep}, X-value: {env.data.qpos[0]}") 


    env.render()



model.save("ppo_cheetah")


plt.figure(figsize=(10, 6))
plt.plot(timesteps, rootx_positions, label="X-value Position")
plt.xlabel("Timesteps")
plt.ylabel("X-value Position")
plt.title("X-value Over Time")
plt.legend()
plt.grid()


plt.savefig("X-value_over_time.png")
plt.close()


obs, _ = env.reset()
for _ in range(100):
    action, _states = model.predict(obs)
    obs, rewards, dones, _, info = env.step(action)
    env.render()