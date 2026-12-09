"""
tetris_env.py - Entorno de Tetris (Gymnasium) para imitation learning / RL.

Uso rapido
----------
    from tetris_env import TetrisEnv

    env = TetrisEnv()
    obs, info = env.reset(seed=0)
    state, reward, terminated, truncated, info = env.step(action)

Jugar a mano (WASD):
    python tetris_env.py            # modo humano
    python tetris_env.py --random   # agente aleatorio (prueba)

Controles (modo humano):
    A / <-   mover izquierda        D / ->   mover derecha
    W / ^    rotar horario          Q        rotar antihorario
    S / v    bajar (soft drop)      ESPACIO  hard drop
    ESC      salir

Acciones (Discrete(7)):
    0 NOOP | 1 LEFT | 2 RIGHT | 3 ROTATE_CW | 4 ROTATE_CCW | 5 SOFT_DROP | 6 HARD_DROP

Observacion (Dict):
    "board"    (20, 10) uint8  tablero con las piezas ya fijadas (0/1)
    "piece"    (20, 10) uint8  pieza activa (0/1)
    "current"  (7,)     uint8  one-hot de la pieza actual  [I, O, T, S, Z, J, L]
    "next"     (n_next, 7) uint8  one-hot de las siguientes piezas
    "features" (N,)     float32 vector derivado (ver FEATURE_NAMES), normalizado a [0, 1]

Recompensa (solo se genera al fijar una pieza; el resto de pasos es 0):
    + piece_placed            por pieza colocada
    + line_total * n          por cada linea limpiada (lineas totales)
    + lines_by_type[n]        bonus segun tipo (1=single, 2=double, 3=triple, 4=tetris)
    + hole * delta_huecos     (peso negativo: penaliza huecos nuevos)
    + height * delta_altura   (peso negativo: penaliza subir la altura maxima)
    + bumpiness * delta_bump  (peso negativo: penaliza superficie irregular)
    + game_over               (peso negativo) al perder
El desglose de cada termino va en info["reward_components"].
"""
from __future__ import annotations

from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# --------------------------------------------------------------------------- #
# Constantes
# --------------------------------------------------------------------------- #
ROWS, COLS = 20, 10
PIECE_NAMES = ["I", "O", "T", "S", "Z", "J", "L"]

_BASE = {
    "I": [[0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]],
    "O": [[1, 1], [1, 1]],
    "T": [[0, 1, 0], [1, 1, 1], [0, 0, 0]],
    "S": [[0, 1, 1], [1, 1, 0], [0, 0, 0]],
    "Z": [[1, 1, 0], [0, 1, 1], [0, 0, 0]],
    "J": [[1, 0, 0], [1, 1, 1], [0, 0, 0]],
    "L": [[0, 0, 1], [1, 1, 1], [0, 0, 0]],
}

# SHAPES[pieza][rotacion] -> tupla de (fila, columna) relativas a la caja de la pieza
SHAPES: list[list[tuple[tuple[int, int], ...]]] = []
BOX_SIZE: list[int] = []
for _name in PIECE_NAMES:
    _m = np.array(_BASE[_name])
    BOX_SIZE.append(len(_m))
    SHAPES.append(
        [
            tuple((int(r), int(c)) for r, c in np.argwhere(np.rot90(_m, -k)))
            for k in range(4)
        ]
    )

PIECE_COLORS = [
    (0, 240, 240), (240, 240, 0), (160, 0, 240), (0, 240, 0),
    (240, 0, 0), (0, 0, 240), (240, 160, 0),
]

DEFAULT_REWARD_WEIGHTS: dict[str, Any] = {
    "piece_placed": 0.1,
    "line_total": 1.0,
    "lines_by_type": {1: 0.0, 2: 1.0, 3: 3.0, 4: 6.0},
    "hole": -0.5,
    "height": -0.05,
    "bumpiness": -0.05,
    "game_over": -5.0,
}

FEATURE_NAMES = (
    [f"height_{i}" for i in range(COLS)]
    + [
        "max_height", "agg_height", "holes", "bumpiness", "wells",
        "almost_full_rows", "piece_col", "piece_row", "piece_rot",
        "ghost_distance", "level", "gravity_progress",
    ]
)
N_FEATURES = len(FEATURE_NAMES)


# --------------------------------------------------------------------------- #
# Metricas del tablero
# --------------------------------------------------------------------------- #
def board_metrics(board: np.ndarray) -> dict[str, Any]:
    """Alturas por columna, huecos, bumpiness, pozos, etc. de un tablero (ROWS, COLS)."""
    filled = board > 0
    has_block = filled.any(axis=0)
    first = np.where(has_block, filled.argmax(axis=0), ROWS)  # fila de la celda mas alta
    heights = ROWS - first
    below_top = np.arange(ROWS)[:, None] > first[None, :]
    holes_per_col = (below_top & ~filled).sum(axis=0)

    wells = 0
    for c in range(COLS):
        neigh = []
        if c > 0:
            neigh.append(heights[c - 1])
        if c < COLS - 1:
            neigh.append(heights[c + 1])
        depth = min(neigh) - heights[c]
        if depth > 0:
            wells += int(depth)

    row_counts = filled.sum(axis=1)
    return {
        "heights": heights.astype(np.int32),
        "holes_per_col": holes_per_col.astype(np.int32),
        "holes": int(holes_per_col.sum()),
        "max_height": int(heights.max()),
        "agg_height": int(heights.sum()),
        "bumpiness": int(np.abs(np.diff(heights)).sum()),
        "wells": wells,
        "almost_full_rows": int(((row_counts >= COLS - 2) & (row_counts < COLS)).sum()),
    }


# --------------------------------------------------------------------------- #
# Entorno
# --------------------------------------------------------------------------- #
class TetrisEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    NOOP, LEFT, RIGHT, ROTATE_CW, ROTATE_CCW, SOFT_DROP, HARD_DROP = range(7)
    ACTION_MEANINGS = ["NOOP", "LEFT", "RIGHT", "ROTATE_CW", "ROTATE_CCW", "SOFT_DROP", "HARD_DROP"]

    CELL = 30
    SIDEBAR = 210

    def __init__(
        self,
        render_mode: str | None = None,
        gravity_steps: int = 10,
        min_gravity_steps: int = 2,
        speed_up: bool = True,
        n_next: int = 3,
        max_steps: int | None = None,
        reward_weights: dict[str, Any] | None = None,
    ):
        """
        gravity_steps:     cada cuantos pasos baja sola la pieza una fila.
        min_gravity_steps: limite inferior al subir de nivel.
        speed_up:          si True, la gravedad se acelera 1 paso por nivel (cada 10 lineas).
        n_next:            cuantas piezas siguientes se exponen en la observacion.
        max_steps:         si se alcanza, truncated=True (None = sin limite).
        reward_weights:    sobrescribe pesos de DEFAULT_REWARD_WEIGHTS.
        """
        super().__init__()
        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self.gravity_steps = gravity_steps
        self.min_gravity_steps = min_gravity_steps
        self.speed_up = speed_up
        self.n_next = n_next
        self.max_steps = max_steps

        rw = {**DEFAULT_REWARD_WEIGHTS, **(reward_weights or {})}
        rw["lines_by_type"] = {
            **DEFAULT_REWARD_WEIGHTS["lines_by_type"],
            **(reward_weights or {}).get("lines_by_type", {}),
        }
        self.rw = rw

        self.action_space = spaces.Discrete(len(self.ACTION_MEANINGS))
        self.observation_space = spaces.Dict(
            {
                "board": spaces.Box(0, 1, (ROWS, COLS), np.uint8),
                "piece": spaces.Box(0, 1, (ROWS, COLS), np.uint8),
                "current": spaces.Box(0, 1, (7,), np.uint8),
                "next": spaces.Box(0, 1, (n_next, 7), np.uint8),
                "features": spaces.Box(0.0, 1.0, (N_FEATURES,), np.float32),
            }
        )

        # estado
        self.board = np.zeros((ROWS, COLS), np.int8)
        self.queue: deque[int] = deque()
        self.piece_id = 0
        self.rot = 0
        self.x = 0
        self.y = 0
        self.gravity_counter = 0
        self.game_over = False
        self._metrics = board_metrics(self.board)
        self._reset_counters()

        # render
        self._pg = None
        self._screen = None
        self._surface = None
        self._clock = None
        self._pending: deque[int] = deque()
        self._held: set[int] = set()

    # ------------------------------------------------------------------ API --
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.board = np.zeros((ROWS, COLS), np.int8)
        self.queue.clear()
        self._refill_queue()
        self._reset_counters()
        self.game_over = False
        self._pending.clear()
        self._spawn()
        self._metrics = board_metrics(self.board)
        if self.render_mode == "human":
            self.render()
        return self._obs(), self._info(self._zero_components(), 0, False)

    def step(self, action):
        if self.game_over:
            return self._obs(), 0.0, True, False, self._info(self._zero_components(), 0, False)

        action = int(action)
        if not 0 <= action < self.action_space.n:
            raise ValueError(f"Accion invalida: {action}")
        self.steps += 1
        locked = False

        if action == self.LEFT:
            self._move(-1)
        elif action == self.RIGHT:
            self._move(1)
        elif action == self.ROTATE_CW:
            self._rotate(1)
        elif action == self.ROTATE_CCW:
            self._rotate(-1)
        elif action == self.SOFT_DROP:
            if self._collides(self.x, self.y + 1, self.rot):
                locked = True
            else:
                self.y += 1
                self.score += 1
                self.gravity_counter = 0
        elif action == self.HARD_DROP:
            d = self._ghost_distance()
            self.y += d
            self.score += 2 * d
            locked = True

        if not locked and action not in (self.SOFT_DROP, self.HARD_DROP):
            self.gravity_counter += 1
            if self.gravity_counter >= self._gravity_interval():
                self.gravity_counter = 0
                if self._collides(self.x, self.y + 1, self.rot):
                    locked = True
                else:
                    self.y += 1

        components = self._zero_components()
        cleared = 0
        if locked:
            cleared, components = self._lock_and_spawn()

        reward = float(sum(components.values()))
        terminated = self.game_over
        truncated = (not terminated) and self.max_steps is not None and self.steps >= self.max_steps

        obs = self._obs()
        info = self._info(components, cleared, locked)
        info["action"] = action
        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, truncated, info

    # --------------------------------------------------------------- logica --
    def _reset_counters(self):
        self.steps = 0
        self.score = 0
        self.lines = 0
        self.pieces_placed = 0
        self.lines_by_type = {1: 0, 2: 0, 3: 0, 4: 0}

    @property
    def level(self) -> int:
        return self.lines // 10

    def _gravity_interval(self) -> int:
        if not self.speed_up:
            return self.gravity_steps
        return max(self.min_gravity_steps, self.gravity_steps - self.level)

    def _refill_queue(self):
        while len(self.queue) < self.n_next + 1:
            self.queue.extend(int(i) for i in self.np_random.permutation(7))  # 7-bag

    def _spawn(self) -> bool:
        """Saca la siguiente pieza. Devuelve True si colisiona nada mas aparecer."""
        self.piece_id = self.queue.popleft()
        self._refill_queue()
        self.rot = 0
        self.x = (COLS - BOX_SIZE[self.piece_id]) // 2
        self.y = -1 if self.piece_id == 0 else 0
        self.gravity_counter = 0
        return self._collides(self.x, self.y, self.rot)

    def _collides(self, x: int, y: int, rot: int) -> bool:
        for r, c in SHAPES[self.piece_id][rot]:
            br, bc = y + r, x + c
            if bc < 0 or bc >= COLS or br >= ROWS:
                return True
            if br >= 0 and self.board[br, bc]:
                return True
        return False

    def _move(self, dx: int):
        if not self._collides(self.x + dx, self.y, self.rot):
            self.x += dx

    def _rotate(self, direction: int):
        new_rot = (self.rot + direction) % 4
        for dx, dy in ((0, 0), (-1, 0), (1, 0), (-2, 0), (2, 0), (0, -1)):  # wall kicks simples
            if not self._collides(self.x + dx, self.y + dy, new_rot):
                self.x += dx
                self.y += dy
                self.rot = new_rot
                return

    def _ghost_distance(self) -> int:
        d = 0
        while not self._collides(self.x, self.y + d + 1, self.rot):
            d += 1
        return d

    def _zero_components(self) -> dict[str, float]:
        return {
            "piece_placed": 0.0, "line_total": 0.0, "lines_by_type": 0.0,
            "holes": 0.0, "height": 0.0, "bumpiness": 0.0, "game_over": 0.0,
        }

    def _lock_and_spawn(self):
        before = self._metrics
        out_of_board = False
        for r, c in SHAPES[self.piece_id][self.rot]:
            br = self.y + r
            if br < 0:
                out_of_board = True
            else:
                self.board[br, self.x + c] = self.piece_id + 1

        full = (self.board > 0).all(axis=1)
        n = int(full.sum())
        level_before = self.level
        if n:
            self.board = np.vstack([np.zeros((n, COLS), np.int8), self.board[~full]])
            self.score += [0, 100, 300, 500, 800][n] * (level_before + 1)
            self.lines += n
            self.lines_by_type[n] += 1
        self.pieces_placed += 1

        after = board_metrics(self.board)
        self._metrics = after

        w = self.rw
        comps = {
            "piece_placed": w["piece_placed"],
            "line_total": w["line_total"] * n,
            "lines_by_type": w["lines_by_type"].get(n, 0.0) if n else 0.0,
            "holes": w["hole"] * (after["holes"] - before["holes"]),
            "height": w["height"] * (after["max_height"] - before["max_height"]),
            "bumpiness": w["bumpiness"] * (after["bumpiness"] - before["bumpiness"]),
            "game_over": 0.0,
        }

        if out_of_board or self._spawn():
            self.game_over = True
            comps["game_over"] = w["game_over"]
        return n, comps

    # ---------------------------------------------------------- observacion --
    def _piece_cells(self):
        return [(self.y + r, self.x + c) for r, c in SHAPES[self.piece_id][self.rot]]

    def _features(self) -> np.ndarray:
        m = self._metrics
        cells = self._piece_cells()
        piece_col = min(c for _, c in cells)
        piece_row = max(0, min(r for r, _ in cells))
        f = np.concatenate(
            [
                m["heights"] / ROWS,
                [
                    m["max_height"] / ROWS,
                    m["agg_height"] / (ROWS * COLS),
                    min(m["holes"] / 20.0, 1.0),
                    min(m["bumpiness"] / 50.0, 1.0),
                    min(m["wells"] / 30.0, 1.0),
                    m["almost_full_rows"] / ROWS,
                    piece_col / COLS,
                    piece_row / ROWS,
                    self.rot / 3.0,
                    self._ghost_distance() / ROWS,
                    min(self.level / 20.0, 1.0),
                    self.gravity_counter / max(1, self._gravity_interval()),
                ],
            ]
        )
        return np.clip(f, 0.0, 1.0).astype(np.float32)

    def _obs(self) -> dict[str, np.ndarray]:
        piece = np.zeros((ROWS, COLS), np.uint8)
        for r, c in self._piece_cells():
            if 0 <= r < ROWS and 0 <= c < COLS:
                piece[r, c] = 1
        current = np.zeros(7, np.uint8)
        current[self.piece_id] = 1
        nxt = np.zeros((self.n_next, 7), np.uint8)
        for i, pid in enumerate(list(self.queue)[: self.n_next]):
            nxt[i, pid] = 1
        return {
            "board": (self.board > 0).astype(np.uint8),
            "piece": piece,
            "current": current,
            "next": nxt,
            "features": self._features(),
        }

    def _info(self, components: dict[str, float], cleared: int, locked: bool) -> dict[str, Any]:
        m = self._metrics
        return {
            "score": self.score,
            "lines": self.lines,
            "lines_by_type": dict(self.lines_by_type),
            "tetrises": self.lines_by_type[4],
            "pieces_placed": self.pieces_placed,
            "level": self.level,
            "holes": m["holes"],
            "max_height": m["max_height"],
            "agg_height": m["agg_height"],
            "bumpiness": m["bumpiness"],
            "wells": m["wells"],
            "heights": m["heights"].copy(),
            "steps": self.steps,
            "piece_locked": locked,
            "lines_cleared": cleared,
            "reward_components": dict(components),
            "game_over": self.game_over,
        }

    # --------------------------------------------------------------- render --
    def _init_render(self):
        import pygame

        self._pg = pygame
        pygame.init()
        self._font = pygame.font.Font(None, 26)
        self._big = pygame.font.Font(None, 44)
        w, h = COLS * self.CELL + self.SIDEBAR, ROWS * self.CELL
        self._surface = pygame.Surface((w, h))
        if self.render_mode == "human":
            pygame.display.set_caption("Tetris")
            self._screen = pygame.display.set_mode((w, h))
            pygame.key.set_repeat(170, 60)
            self._clock = pygame.time.Clock()

    def _draw(self):
        pg, s, cs = self._pg, self._surface, self.CELL
        s.fill((20, 20, 28))
        # tablero
        for r in range(ROWS):
            for c in range(COLS):
                v = self.board[r, c]
                rect = (c * cs, r * cs, cs, cs)
                if v:
                    pg.draw.rect(s, PIECE_COLORS[v - 1], rect)
                    pg.draw.rect(s, (0, 0, 0), rect, 1)
                else:
                    pg.draw.rect(s, (40, 40, 52), rect, 1)
        if not self.game_over:
            d = self._ghost_distance()
            for r, c in SHAPES[self.piece_id][self.rot]:
                br, bc = self.y + r, self.x + c
                if br + d >= 0:
                    pg.draw.rect(s, (110, 110, 130), (bc * cs, (br + d) * cs, cs, cs), 2)
            for br, bc in self._piece_cells():
                if br >= 0:
                    rect = (bc * cs, br * cs, cs, cs)
                    pg.draw.rect(s, PIECE_COLORS[self.piece_id], rect)
                    pg.draw.rect(s, (0, 0, 0), rect, 1)
        # barra lateral
        x0 = COLS * cs + 20
        s.blit(self._font.render("SIGUIENTES", True, (200, 200, 210)), (x0, 10))
        mini = 18
        for i, pid in enumerate(list(self.queue)[: self.n_next]):
            for r, c in SHAPES[pid][0]:
                pg.draw.rect(s, PIECE_COLORS[pid], (x0 + c * mini, 40 + i * 70 + r * mini, mini, mini))
        lines = [
            f"Score:   {self.score}",
            f"Lineas:  {self.lines}",
            f"Nivel:   {self.level}",
            f"Piezas:  {self.pieces_placed}",
            f"Huecos:  {self._metrics['holes']}",
            f"Altura:  {self._metrics['max_height']}",
            f"Bumpy:   {self._metrics['bumpiness']}",
            f"Tetris:  {self.lines_by_type[4]}",
        ]
        y0 = 40 + self.n_next * 70 + 20
        for i, t in enumerate(lines):
            s.blit(self._font.render(t, True, (230, 230, 240)), (x0, y0 + i * 26))
        if self.game_over:
            txt = self._big.render("GAME OVER", True, (255, 80, 80))
            s.blit(txt, (COLS * cs // 2 - txt.get_width() // 2, ROWS * cs // 2 - 20))

    def render(self):
        if self.render_mode is None:
            return None
        if self._pg is None:
            self._init_render()
        self._draw()
        if self.render_mode == "human":
            self._pg.event.pump()
            self._screen.blit(self._surface, (0, 0))
            self._pg.display.flip()
            self._clock.tick(self.metadata["render_fps"])
            return None
        return np.transpose(self._pg.surfarray.array3d(self._surface), (1, 0, 2))

    def close(self):
        if self._pg is not None:
            self._pg.quit()
            self._pg = None

    # ------------------------------------------------------- control humano --
    def get_human_action(self) -> int | None:
        """Lee el teclado (WASD) y devuelve una accion. None = el usuario quiere salir."""
        if self.render_mode != "human":
            raise RuntimeError("get_human_action requiere render_mode='human'")
        if self._pg is None:
            self._init_render()
        pg = self._pg
        keymap = {
            pg.K_a: self.LEFT, pg.K_LEFT: self.LEFT,
            pg.K_d: self.RIGHT, pg.K_RIGHT: self.RIGHT,
            pg.K_w: self.ROTATE_CW, pg.K_UP: self.ROTATE_CW,
            pg.K_q: self.ROTATE_CCW,
            pg.K_s: self.SOFT_DROP, pg.K_DOWN: self.SOFT_DROP,
            pg.K_SPACE: self.HARD_DROP,
        }
        no_repeat = {pg.K_w, pg.K_UP, pg.K_q, pg.K_SPACE}
        for e in pg.event.get():
            if e.type == pg.QUIT:
                return None
            if e.type == pg.KEYUP:
                self._held.discard(e.key)
            elif e.type == pg.KEYDOWN:
                if e.key == pg.K_ESCAPE:
                    return None
                if e.key in no_repeat and e.key in self._held:
                    continue
                self._held.add(e.key)
                a = keymap.get(e.key)
                if a is not None and len(self._pending) < 4:
                    self._pending.append(a)
        return self._pending.popleft() if self._pending else self.NOOP


# --------------------------------------------------------------------------- #
# Utilidades de prueba / juego
# --------------------------------------------------------------------------- #
def play_human(gravity_steps: int = 15, **env_kwargs):
    """Partida manual con WASD. Reinicia al hacer game over; ESC para salir."""
    env = TetrisEnv(render_mode="human", gravity_steps=gravity_steps, **env_kwargs)
    obs, info = env.reset()
    total = 0.0
    while True:
        action = env.get_human_action()
        if action is None:
            break
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        if terminated or truncated:
            print(f"Fin: score={info['score']} lineas={info['lines']} piezas={info['pieces_placed']} "
                  f"tetrises={info['tetrises']} reward_total={total:.2f}")
            env._pg.time.wait(1200)
            obs, info = env.reset()
            total = 0.0
    env.close()


def run_random(episodes: int = 3, render: bool = False):
    env = TetrisEnv(render_mode="human" if render else None, gravity_steps=5, max_steps=5000)
    for ep in range(episodes):
        obs, info = env.reset(seed=ep)
        total, done = 0.0, False
        while not done:
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            total += reward
            done = terminated or truncated
        print(f"ep {ep}: reward={total:.2f} score={info['score']} lineas={info['lines']} "
              f"piezas={info['pieces_placed']} huecos={info['holes']} altura={info['max_height']} "
              f"bump={info['bumpiness']} pasos={info['steps']}")
    env.close()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--random", action="store_true", help="agente aleatorio (sin ventana)")
    ap.add_argument("--render", action="store_true", help="con --random, muestra la ventana")
    ap.add_argument("--gravity", type=int, default=15, help="pasos por caida en modo humano")
    args = ap.parse_args()
    if args.random:
        run_random(render=args.render)
    else:
        play_human(gravity_steps=args.gravity)