import os
from collections import deque
from typing import Callable

import ale_py
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

gym.register_envs(ale_py)


# ---------------------------------------------------------------------------
# 1. Stabilized Observation & Lock-Only Potential Shaping Wrapper
# ---------------------------------------------------------------------------
class TetrisFeatureWrapper(gym.Wrapper):
    """
    Extracts a stabilized 2x22x10 binary board (Channel 0: locked stack,
    Channel 1: active piece), 12 normalized heuristic features, and optional
    potential-based reward shaping triggered only when the locked stack changes.
    """

    def __init__(
        self,
        env: gym.Env,
        y_bounds: tuple[int, int] = (27, 203),  # 176 px -> 22 rows * 8 px
        x_bounds: tuple[int, int] = (22, 62),   # 40 px  -> 10 cols * 4 px
        bg_color: tuple[int, int, int] = (111, 111, 111),
        color_tol: int = 10,
        use_shaping: bool = True,
    ):
        super().__init__(env)
        self.rows = 22
        self.cols = 10
        self.y0, self.y1 = y_bounds
        self.x0, self.x1 = x_bounds
        self.bg_color = np.array(bg_color, dtype=np.int16)
        self.color_tol = color_tol
        self.use_shaping = use_shaping

        self.observation_space = spaces.Dict(
            {
                "board": spaces.Box(
                    low=0.0, high=1.0, shape=(2, self.rows, self.cols), dtype=np.float32
                ),
                # [10 column heights, holes, bumpiness] normalized to [0, 1]
                "features": spaces.Box(
                    low=0.0, high=1.0, shape=(self.cols + 2,), dtype=np.float32
                ),
            }
        )

        self.last_locked = np.zeros((self.rows, self.cols), dtype=np.uint8)
        self.prev_potential = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_locked = np.zeros((self.rows, self.cols), dtype=np.uint8)
        self.prev_potential = 0.0
        processed_obs, _, _ = self._process_obs(obs)
        return processed_obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        processed_obs, locked, stack_changed = self._process_obs(obs)

        raw_reward = float(reward)
        info["raw_reward"] = raw_reward

        if self.use_shaping:
            shaped_reward = raw_reward * 5.0  # Prioritize real line clears
            if stack_changed:
                new_potential = self._board_potential(locked)
                shaped_reward += new_potential - self.prev_potential
                self.prev_potential = new_potential
            if terminated:
                shaped_reward -= 2.0  # Top-out penalty
            reward = shaped_reward
        else:
            reward = raw_reward

        return processed_obs, reward, terminated, truncated, info

    def _process_obs(
        self, frame: np.ndarray
    ) -> tuple[dict[str, np.ndarray], np.ndarray, bool]:
        full_board = self._extract_board(frame)
        locked, active, stack_changed = self._split_locked_and_active(full_board)
        features = self._compute_features(locked)

        board_2ch = np.stack([locked, active], axis=0).astype(np.float32)
        return {"board": board_2ch, "features": features}, locked, stack_changed

    def _extract_board(self, frame: np.ndarray) -> np.ndarray:
        crop = frame[self.y0 : self.y1, self.x0 : self.x1]
        cell_h = crop.shape[0] // self.rows
        cell_w = crop.shape[1] // self.cols

        trimmed = crop[: self.rows * cell_h, : self.cols * cell_w]
        cells = trimmed.reshape(self.rows, cell_h, self.cols, cell_w, 3)

        center_pixels = cells[:, cell_h // 2, :, cell_w // 2, :].astype(np.int16)
        diff = np.abs(center_pixels - self.bg_color).max(axis=-1)
        return (diff > self.color_tol).astype(np.uint8)

    def _bfs_from_bottom(
        self, full_board: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        locked = np.zeros_like(full_board)
        queue = deque()

        bottom_row = self.rows - 1
        for c in range(self.cols):
            if full_board[bottom_row, c]:
                locked[bottom_row, c] = 1
                queue.append((bottom_row, c))

        while queue:
            r, c = queue.popleft()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if (
                    0 <= nr < self.rows
                    and 0 <= nc < self.cols
                    and full_board[nr, nc]
                    and not locked[nr, nc]
                ):
                    locked[nr, nc] = 1
                    queue.append((nr, nc))

        active = full_board - locked
        return locked, active

    def _split_locked_and_active(
        self, full_board: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        bfs_locked, bfs_active = self._bfs_from_bottom(full_board)
        active_cells = int(bfs_active.sum())
        stack_changed = False

        # Accept a new locked stack only when the active piece is cleanly detached
        # (1..4 cells) or after a complete clear shrinks the board with no floating debris.
        if (1 <= active_cells <= 4) or (
            active_cells == 0 and int(full_board.sum()) < int(self.last_locked.sum())
        ):
            if not np.array_equal(bfs_locked, self.last_locked):
                stack_changed = True
                self.last_locked = bfs_locked.copy()
            locked, active = bfs_locked, bfs_active
        else:
            # Active piece is touching a column wall or floor: keep previous clean stack
            locked = self.last_locked
            active = np.clip(
                full_board.astype(np.int8) - locked.astype(np.int8), 0, 1
            ).astype(np.uint8)

        return locked, active, stack_changed

    def _board_metrics(
        self, locked_board: np.ndarray
    ) -> tuple[np.ndarray, int, int]:
        has_block = locked_board.any(axis=0)
        first_occupied = locked_board.argmax(axis=0)
        heights = np.where(has_block, self.rows - first_occupied, 0)

        block_above = np.maximum.accumulate(locked_board, axis=0)
        holes = int(np.sum((locked_board == 0) & (block_above == 1)))
        bumpiness = int(np.sum(np.abs(np.diff(heights))))
        return heights, holes, bumpiness

    def _board_potential(self, locked_board: np.ndarray) -> float:
        heights, holes, bumpiness = self._board_metrics(locked_board)
        agg_height = float(np.sum(heights))
        return -(0.35 * holes + 0.05 * bumpiness + 0.02 * agg_height)

    def _compute_features(self, locked_board: np.ndarray) -> np.ndarray:
        heights, holes, bumpiness = self._board_metrics(locked_board)

        norm_heights = heights / float(self.rows)
        norm_holes = holes / float(self.rows * self.cols)
        norm_bumpiness = bumpiness / float((self.cols - 1) * self.rows)

        return np.concatenate(
            [norm_heights, [norm_holes, norm_bumpiness]]
        ).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Compact CNN + LayerNorm MLP Feature Extractor
# ---------------------------------------------------------------------------
class TetrisCNNMLPExtractor(BaseFeaturesExtractor):
    """
    Downsampled CNN for the 2x22x10 board + LayerNorm MLP for the 12 scalar features.
    """

    def __init__(
        self,
        observation_space: spaces.Dict,
        cnn_output_dim: int = 128,
        mlp_output_dim: int = 32,
    ):
        super().__init__(
            observation_space, features_dim=cnn_output_dim + mlp_output_dim
        )

        board_shape = observation_space["board"].shape       # (2, 22, 10)
        features_dim = observation_space["features"].shape[0]  # 12

        self.cnn = nn.Sequential(
            nn.Conv2d(board_shape[0], 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # -> (64, 11, 5)
            nn.ReLU(),
            nn.Conv2d(64, 16, kernel_size=1),                       # -> (16, 11, 5)
            nn.ReLU(),
            nn.Flatten(),                                           # 880 units
        )

        with torch.no_grad():
            n_flatten = self.cnn(torch.zeros(1, *board_shape)).shape[1]

        self.cnn_linear = nn.Sequential(
            nn.Linear(n_flatten, cnn_output_dim),
            nn.LayerNorm(cnn_output_dim),
            nn.ReLU(),
        )

        self.mlp = nn.Sequential(
            nn.Linear(features_dim, 64),
            nn.ReLU(),
            nn.Linear(64, mlp_output_dim),
            nn.LayerNorm(mlp_output_dim),
            nn.ReLU(),
        )

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        board_emb = self.cnn_linear(self.cnn(observations["board"]))
        feat_emb = self.mlp(observations["features"])
        return torch.cat([board_emb, feat_emb], dim=1)


# ---------------------------------------------------------------------------
# 3. Schedules, Environment Factory & Training Loop
# ---------------------------------------------------------------------------
def linear_schedule(initial_lr: float, final_lr: float = 1e-5) -> Callable[[float], float]:
    def func(progress_remaining: float) -> float:
        return final_lr + progress_remaining * (initial_lr - final_lr)

    return func


def make_tetris_env(use_shaping: bool = True) -> gym.Env:
    gym.register_envs(ale_py)  # Ensures ALE namespace is registered in SubprocVecEnv workers
    env = gym.make("ALE/Tetris-v5", repeat_action_probability=0.0)
    return TetrisFeatureWrapper(env, use_shaping=use_shaping)


def main():
    gym.register_envs(ale_py)

    log_dir = "./logs/tetris_ppo"
    ckpt_dir = "./checkpoints/tetris_ppo"
    best_model_dir = "./models/best_tetris_ppo"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)

    n_envs = 8
    train_env = make_vec_env(
        make_tetris_env,
        n_envs=n_envs,
        seed=42,
        vec_env_cls=SubprocVecEnv,
        env_kwargs={"use_shaping": True},
    )
    train_env = VecNormalize(
        train_env,
        norm_obs=False,
        norm_reward=True,
        clip_reward=10.0,
    )

    # Keep eval rewards unnormalized so EvalCallback tracks true returns cleanly
    eval_env = make_vec_env(
        make_tetris_env,
        n_envs=1,
        seed=100,
        env_kwargs={"use_shaping": True},
    )
    eval_env = VecNormalize(
        eval_env,
        training=False,
        norm_obs=False,
        norm_reward=False,
    )

    policy_kwargs = dict(
        features_extractor_class=TetrisCNNMLPExtractor,
        features_extractor_kwargs=dict(cnn_output_dim=128, mlp_output_dim=32),
        net_arch=dict(pi=[128, 64], vf=[128, 64]),
        share_features_extractor=False,  # Isolates policy CNN from critic value spikes
        normalize_images=False,          # Keep [0, 1] binary board unscaled
    )

    model = PPO(
        policy="MultiInputPolicy",
        env=train_env,
        policy_kwargs=policy_kwargs,
        learning_rate=linear_schedule(2.5e-4, 1e-5),
        n_steps=1024,          # 1,024 * 8 envs = 8,192 steps per rollout
        batch_size=256,
        n_epochs=4,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        target_kl=0.02,        # Stops epoch early if policy shifts too aggressively
        ent_coef=0.01,
        max_grad_norm=0.5,
        tensorboard_log=log_dir,
        verbose=1,
        device="auto",
    )

    checkpoint_cb = CheckpointCallback(
        save_freq=max(50_000 // n_envs, 1),
        save_path=ckpt_dir,
        name_prefix="ppo_tetris",
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=best_model_dir,
        log_path=log_dir,
        eval_freq=max(25_000 // n_envs, 1),
        n_eval_episodes=5,
        deterministic=True,
    )

    total_timesteps = 10_000_000
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=CallbackList([checkpoint_cb, eval_cb]),
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted. Saving current model...")
    finally:
        model.save("./models/tetris_ppo_final")
        train_env.save("./models/vec_normalize.pkl")
        train_env.close()
        eval_env.close()
        print("Saved final model to ./models/tetris_ppo_final.zip")


if __name__ == "__main__":
    main()