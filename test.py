import gymnasium as gym
import ale_py
gym.register_envs(ale_py)

env=gym.make("ALE/Tetris-v5",render_mode="rgb_array",obs_type="ram",repeat_action_probability=0.0)

state, info = env.reset()

print("Shape:", state.shape)
print("Dtype:", state.dtype)
print("Espacio:", env.observation_space)
print("Acciones:", env.unwrapped.get_action_meanings())