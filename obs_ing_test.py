import argparse
from collections import deque
from pathlib import Path

import ale_py
import gymnasium as gym
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from PIL import Image
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

gym.register_envs(ale_py)


# ---------------------------------------------------------------------------
# 1. Wrapper & Feature Extractor
#    (Kept in __main__ scope so PPO.load() unpickles cleanly regardless of
#     how the training script was named.)
# ---------------------------------------------------------------------------
class TetrisFeatureWrapper(gym.ObservationWrapper):
    def __init__(
        self,
        env: gym.Env,
        y_bounds: tuple[int, int] = (27, 203),
        x_bounds: tuple[int, int] = (22, 62),
        bg_color: tuple[int, int, int] = (111, 111, 111),
        color_tol: int = 10,
    ):
        super().__init__(env)
        self.rows = 22
        self.cols = 10
        self.y0, self.y1 = y_bounds
        self.x0, self.x1 = x_bounds
        self.bg_color = np.array(bg_color, dtype=np.int16)
        self.color_tol = color_tol

        self.observation_space = spaces.Dict(
            {
                "board": spaces.Box(
                    low=0.0, high=1.0, shape=(2, self.rows, self.cols), dtype=np.float32
                ),
                "features": spaces.Box(
                    low=0.0, high=1.0, shape=(self.cols + 2,), dtype=np.float32
                ),
            }
        )

    def observation(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        full_board = self._extract_board(obs)
        locked, active = self._split_locked_and_active(full_board)
        features = self._compute_features(locked)
        board_2ch = np.stack([locked, active], axis=0).astype(np.float32)
        return {"board": board_2ch, "features": features}

    def _extract_board(self, frame: np.ndarray) -> np.ndarray:
        crop = frame[self.y0 : self.y1, self.x0 : self.x1]
        cell_h = crop.shape[0] // self.rows
        cell_w = crop.shape[1] // self.cols
        trimmed = crop[: self.rows * cell_h, : self.cols * cell_w]
        cells = trimmed.reshape(self.rows, cell_h, self.cols, cell_w, 3)
        center_pixels = cells[:, cell_h // 2, :, cell_w // 2, :].astype(np.int16)
        diff = np.abs(center_pixels - self.bg_color).max(axis=-1)
        return (diff > self.color_tol).astype(np.uint8)

    def _split_locked_and_active(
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

    def _compute_features(self, locked_board: np.ndarray) -> np.ndarray:
        has_block = locked_board.any(axis=0)
        first_occupied = locked_board.argmax(axis=0)
        heights = np.where(has_block, self.rows - first_occupied, 0)

        block_above = np.maximum.accumulate(locked_board, axis=0)
        holes = int(np.sum((locked_board == 0) & (block_above == 1)))
        bumpiness = int(np.sum(np.abs(np.diff(heights))))

        norm_heights = heights / float(self.rows)
        norm_holes = holes / float(self.rows * self.cols)
        norm_bumpiness = bumpiness / float((self.cols - 1) * self.rows)
        return np.concatenate([norm_heights, [norm_holes, norm_bumpiness]]).astype(
            np.float32
        )


class TetrisCNNMLPExtractor(BaseFeaturesExtractor):
    def __init__(
        self,
        observation_space: spaces.Dict,
        cnn_output_dim: int = 128,
        mlp_output_dim: int = 32,
    ):
        super().__init__(
            observation_space, features_dim=cnn_output_dim + mlp_output_dim
        )
        board_shape = observation_space["board"].shape
        features_dim = observation_space["features"].shape[0]

        self.cnn = nn.Sequential(
            nn.Conv2d(board_shape[0], 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flatten = self.cnn(torch.zeros(1, *board_shape)).shape[1]

        self.cnn_linear = nn.Sequential(
            nn.Linear(n_flatten, cnn_output_dim),
            nn.ReLU(),
        )
        self.mlp = nn.Sequential(
            nn.Linear(features_dim, 64),
            nn.ReLU(),
            nn.Linear(64, mlp_output_dim),
            nn.ReLU(),
        )

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        board_emb = self.cnn_linear(self.cnn(observations["board"]))
        feat_emb = self.mlp(observations["features"])
        return torch.cat([board_emb, feat_emb], dim=1)


# ---------------------------------------------------------------------------
# 2. Policy Introspection (Action Probs, Critic Value, Input Saliency)
# ---------------------------------------------------------------------------
def inspect_policy(
    model: PPO, obs: dict[str, np.ndarray], deterministic: bool = True
) -> tuple[int, np.ndarray, float, np.ndarray]:
    """
    Runs a forward + backward pass on the current observation to extract:
      - chosen action
      - action probability distribution pi(a|s)
      - critic value estimate V(s)
      - 22x10 spatial saliency map over the board channels
    """
    obs_tensor, _ = model.policy.obs_to_tensor(obs)

    board_t = obs_tensor["board"].detach().clone().requires_grad_(True)
    feat_t = obs_tensor["features"].detach()
    grad_obs = {"board": board_t, "features": feat_t}

    dist = model.policy.get_distribution(grad_obs)
    probs = dist.distribution.probs.detach().cpu().numpy()[0]

    if deterministic:
        action = int(np.argmax(probs))
    else:
        action = int(dist.sample().cpu().item())

    # Backpropagate log-prob of the chosen action to visualize spatial sensitivity
    action_t = torch.tensor([action], device=board_t.device)
    log_prob = dist.log_prob(action_t)
    model.policy.zero_grad()
    log_prob.backward()

    saliency = board_t.grad.abs().sum(dim=1).squeeze(0).detach().cpu().numpy()
    if saliency.max() > 0:
        saliency = saliency / saliency.max()

    with torch.no_grad():
        value = float(model.policy.predict_values(obs_tensor).cpu().item())

    return action, probs, value, saliency


# ---------------------------------------------------------------------------
# 3. Interactive Visualization Loop
# ---------------------------------------------------------------------------
def run_visualizer(
    model_path: str,
    episodes: int = 3,
    fps: int = 20,
    deterministic: bool = True,
    save_gif: str | None = None,
):
    model = PPO.load(model_path, device="auto")
    base_env = gym.make("ALE/Tetris-v5", render_mode="rgb_array")
    env = TetrisFeatureWrapper(base_env)
    action_names = base_env.unwrapped.get_action_meanings()

    # Interactive control state
    state = {
        "paused": False,
        "step_once": False,
        "deterministic": deterministic,
        "reset": False,
        "quit": False,
    }

    def on_key(event):
        if event.key == " ":
            state["paused"] = not state["paused"]
        elif event.key == "right":
            state["step_once"] = True
        elif event.key == "s":
            state["deterministic"] = not state["deterministic"]
        elif event.key == "r":
            state["reset"] = True
        elif event.key in ("q", "escape"):
            state["quit"] = True

    plt.ion()
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.patch.set_facecolor("#121417")

    for ax in axes.flat:
        ax.set_facecolor("#1b1f24")
        ax.tick_params(colors="#c9d1d9", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#30363d")

    ax_raw, ax_board, ax_sal = axes[0]
    ax_feat, ax_probs, ax_val = axes[1]

    recorded_frames: list[Image.Image] = []

    for ep in range(1, episodes + 1):
        if state["quit"]:
            break

        obs, _ = env.reset(seed=100 + ep)
        done = False
        step_idx = 0
        ep_reward = 0.0
        value_history: list[float] = []

        while not done and not state["quit"]:
            if state["reset"]: 
                state["reset"] = False
                break

            if state["paused"] and not state["step_once"]:
                plt.pause(0.05)
                continue
            state["step_once"] = False

            # 1. Inspect policy & step environment
            action, probs, value, saliency = inspect_policy(
                model, obs, deterministic=state["deterministic"]
            )
            next_obs, reward, terminated, truncated, _ = env.step(action)
            raw_frame = base_env.render()

            done = terminated or truncated
            ep_reward += float(reward)
            step_idx += 1
            value_history.append(value)

            # 2. Render Dashboard
            mode_str = "DETERMINISTIC" if state["deterministic"] else "STOCHASTIC"
            pause_str = " [PAUSED]" if state["paused"] else ""
            fig.suptitle(
                f"Episode {ep}/{episodes} | Step {step_idx} | Score: {ep_reward:.0f} | "
                f"Policy: {mode_str}{pause_str}\n"
                f"Controls: [Space] Pause  [→] Step  [S] Toggle Mode  [R] Reset  [Q] Quit",
                color="#f0f6fc",
                fontsize=11,
                fontweight="bold",
            )

            # Panel 1: Raw Atari RGB + Wrapper Crop Box
            ax_raw.clear()
            ax_raw.imshow(raw_frame)
            crop_rect = patches.Rectangle(
                (env.x0, env.y0),
                env.x1 - env.x0,
                env.y1 - env.y0,
                linewidth=1.5,
                edgecolor="#58a6ff",
                facecolor="none",
                linestyle="--",
            )
            ax_raw.add_patch(crop_rect)
            ax_raw.set_title("1. Raw Frame & Wrapper Crop", color="#f0f6fc", fontsize=9.5)
            ax_raw.axis("off")

            # Panel 2: Extracted 2-Channel Board (0=Empty, 1=Locked, 2=Active)
            ax_board.clear()
            locked = obs["board"][0]
            active = obs["board"][1]
            composite = np.zeros((env.rows, env.cols, 3), dtype=np.float32)
            composite[:] = [0.11, 0.13, 0.16]       # Background
            composite[locked > 0] = [0.22, 0.55, 0.95]  # Blue: Locked stack
            composite[active > 0] = [0.98, 0.55, 0.18]  # Orange: Active piece
            ax_board.imshow(composite, aspect="equal")
            ax_board.set_xticks(np.arange(-0.5, env.cols, 1), minor=True)
            ax_board.set_yticks(np.arange(-0.5, env.rows, 1), minor=True)
            ax_board.grid(which="minor", color="#30363d", linewidth=0.6)
            ax_board.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
            ax_board.set_title(
                "2. CNN Input (Blue: Locked | Orange: Active)", color="#f0f6fc", fontsize=9.5
            )

            # Panel 3: Spatial Saliency Map
            ax_sal.clear()
            ax_sal.imshow(composite * 0.45)  # Dimmed board context underneath
            ax_sal.imshow(saliency, cmap="hot", alpha=0.75, vmin=0.0, vmax=1.0)
            ax_sal.set_xticks(np.arange(-0.5, env.cols, 1), minor=True)
            ax_sal.set_yticks(np.arange(-0.5, env.rows, 1), minor=True)
            ax_sal.grid(which="minor", color="#30363d", linewidth=0.6)
            ax_sal.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
            ax_sal.set_title("3. CNN Saliency (Gradient Focus)", color="#f0f6fc", fontsize=9.5)

            # Panel 4: Heuristic Features (Heights + Holes + Bumpiness)
            ax_feat.clear()
            heights_px = obs["features"][: env.cols] * env.rows
            holes_cnt = round(float(obs["features"][env.cols]) * (env.rows * env.cols))
            bump_cnt = round(float(obs["features"][env.cols + 1]) * ((env.cols - 1) * env.rows))
            ax_feat.bar(range(env.cols), heights_px, color="#3fb950", width=0.7)
            ax_feat.set_ylim(0, env.rows)
            ax_feat.set_xticks(range(env.cols))
            ax_feat.set_ylabel("Height (cells)", color="#c9d1d9", fontsize=8)
            ax_feat.set_title(
                f"4. MLP Features | Holes: {holes_cnt} | Bumpiness: {bump_cnt}",
                color="#f0f6fc",
                fontsize=9.5,
            )

            # Panel 5: Action Probabilities
            ax_probs.clear()
            bar_colors = [
                "#f78166" if i == action else "#58a6ff" for i in range(len(action_names))
            ]
            ax_probs.barh(action_names, probs, color=bar_colors)
            ax_probs.set_xlim(0, 1.0)
            ax_probs.invert_yaxis()
            ax_probs.set_xlabel("Probability", color="#c9d1d9", fontsize=8)
            ax_probs.set_title(
                f"5. Policy π(a|s) → Chosen: {action_names[action]}",
                color="#f0f6fc",
                fontsize=9.5,
            )

            # Panel 6: Critic Value Estimate V(s)
            ax_val.clear()
            recent_vals = value_history[-150:]
            ax_val.plot(recent_vals, color="#d2a8ff", linewidth=1.6)
            ax_val.set_ylabel("Estimated Return V(s)", color="#c9d1d9", fontsize=8)
            ax_val.set_xlabel("Recent Steps", color="#c9d1d9", fontsize=8)
            ax_val.set_title(
                f"6. Critic Value V(s): {value:.2f}", color="#f0f6fc", fontsize=9.5
            )

            plt.tight_layout(rect=[0, 0, 1, 0.93])
            fig.canvas.draw()

            if save_gif:
                rgba = np.asarray(fig.canvas.buffer_rgba())
                recorded_frames.append(Image.fromarray(rgba).convert("RGB"))

            plt.pause(1.0 / max(fps, 1))
            obs = next_obs

    env.close()
    plt.ioff()
    plt.close(fig)

    if save_gif and recorded_frames:
        out_path = Path(save_gif)
        recorded_frames[0].save(
            out_path,
            save_all=True,
            append_images=recorded_frames[1:],
            duration=int(1000 / max(fps, 1)),
            loop=0,
        )
        print(f"Saved visualization GIF ({len(recorded_frames)} frames) to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize trained Tetris PPO agent")
    parser.add_argument(
        "--model",
        type=str,
        default="./models/best_tetris_ppo/best_model.zip",
        help="Path to saved SB3 PPO .zip model (best_model.zip or tetris_ppo_final.zip)",
    )
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes to run")
    parser.add_argument("--fps", type=int, default=20, help="Playback speed in frames/sec")
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions from policy distribution instead of argmax",
    )
    parser.add_argument(
        "--save-gif",
        type=str,
        default=None,
        help="Optional output path to record a GIF (e.g., tetris_eval.gif)",
    )
    args = parser.parse_args()

    run_visualizer(
        model_path=args.model,
        episodes=args.episodes,
        fps=args.fps,
        deterministic=not args.stochastic,
        save_gif=args.save_gif,
    )