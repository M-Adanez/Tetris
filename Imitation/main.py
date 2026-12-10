import gymnasium as gym
import ale_py
import random
from utils import *

from tetris_env import TetrisEnv

gym.register_envs(ale_py)

BASE.mkdir(exist_ok=True)
PATH_MODELO.mkdir(exist_ok=True)
PATH_DATA.mkdir(exist_ok=True)

SEED = random.randint(0, 2**32 - 1)
PORCENTAJE_GUARDADO=1
PARTIDAS=3
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

env=TetrisEnv(render_mode="human")

# state,_=env.reset(seed=SEED)

modo=Modo.RED

modelo=Red2().to(device)
states,actions=cargar_datos(modelo,device,path_datos=Path("Imitation")/"Data"/"data.npz")

clock = pygame.time.Clock()
if modo==Modo.EXPERTO:
    #Asi tiene varios inicios para empezar

    for p in range(PARTIDAS):

        state, info = env.reset()

        for _ in range(2000):#100 acciones por partida
            action=env.get_human_action()

            if action != 0 or random.random() < PORCENTAJE_GUARDADO: #gaurdar solo algunas acciones que sean menores que 0
                states.append(state)#normalizar estado de imagen
                actions.append(action)
                pass
            
            state, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
            # clock.tick(10) #SIN ESTO VA A TODA LECHE


    print("GUARDANDO DATOS")
    guardar_datos(modelo,states,actions)
    print("DATOS GUARDADOS")

if modo==Modo.RED:
    env.metadata["render_fps"]=200
    if ENTRENAR_MODELO:=True:
        modelo=entrenar_modelo(modelo,states,actions,device)
        guardar_datos(modelo)
    else:
        modelo=Red2().to(device)
        cargar_datos(modelo,device)
    movimientos = [0, 0, 0, 0, 0, 0, 0]
    for p in range(1):
        state, _ = env.reset()
        for _ in range(2000):#100 acciones por partida
            modelo.eval()
            with torch.no_grad():
                board = torch.tensor(state["board"], dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
                piece = torch.tensor(state["piece"], dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
                current = torch.tensor(state["current"], dtype=torch.float32, device=device).unsqueeze(0)
                next_p = torch.tensor(state["next"], dtype=torch.float32, device=device).unsqueeze(0)
                features = torch.tensor(state["features"], dtype=torch.float32, device=device).unsqueeze(0)

                probs = modelo(board, piece, current, next_p, features)
                accion_red = int(torch.argmax(probs, dim=-1).item())
                movimientos[accion_red] += 1

            # dibujar_frame(iniciar_ventana(), env.render())
            
            state, reward, terminated, truncated, info = env.step(accion_red)
            if terminated or truncated:
                break
            # clock.tick(5) #SIN ESTO VA A TODA LECHE
        print(f"Partida {p + 1} | Acciones IA [NADA, ROT, DER, IZQ, ABAJO]: {movimientos}")
        

