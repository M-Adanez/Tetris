
import gymnasium as gym
import ale_py
import numpy as np
import json

gym.register_envs(ale_py)

env = gym.make(
    "ALE/Tetris-v5",
    obs_type="ram",
    render_mode=None,
    repeat_action_probability=0.0
)

state, info = env.reset(seed=42)

print("=" * 70)
print("INFORMACIÓN DEL ENTORNO")
print("=" * 70)
print("Observación:", state.shape)
print("Tipo:", state.dtype)
print("Espacio:", env.observation_space)
print("Acciones:", env.action_space)

# Guardamos los estados para comparar
historial = []
acciones = [0, 1, 2, 3, 4]

print("\n" + "=" * 70)
print("EXPLORACIÓN DE RAM")
print("=" * 70)

for paso in range(150):

    action = acciones[paso % len(acciones)]

    old_state = state.copy()

    state, reward, terminated, truncated, info = env.step(action)

    historial.append({
        "paso": paso,
        "accion": action,
        "reward": reward,
        "ram": state.copy()
    })

    if terminated or truncated:
        state, _ = env.reset()

# Matriz: filas = pasos, columnas = bytes
ram = np.array([x["ram"] for x in historial])

print("\n" + "=" * 70)
print("ANÁLISIS DE LOS 128 BYTES")
print("=" * 70)

print("Matriz:", ram.shape)

for i in range(128):
    valores = ram[:, i]

    if len(np.unique(valores)) > 1:
        print(
            f"RAM[{i:03d}] | "
            f"MIN={valores.min():3d} | "
            f"MAX={valores.max():3d} | "
            f"ÚNICOS={len(np.unique(valores)):3d} | "
            f"PRIMEROS={valores[:15].tolist()}"
        )

print("\n" + "=" * 70)
print("ESTADOS INICIALES")
print("=" * 70)

for i in range(min(5, len(ram))):
    print(f"\nPaso {i} | Acción {historial[i]['accion']}")
    print(ram[i].tolist())

# Guardar todo para analizarlo posteriormente
np.savez_compressed(
    "ram_analysis.npz",
    ram=ram,
    actions=np.array([x["accion"] for x in historial]),
    rewards=np.array([x["reward"] for x in historial])
)

print("\nArchivo generado: ram_analysis.npz")

env.close()
