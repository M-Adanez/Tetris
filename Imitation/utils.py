import torch
import torch.nn as nn
import torch.optim as optim
import pygame
from enum import Enum
from pathlib import Path
import numpy as np
import os

BASE=Path("./Imitation")
PATH_MODELO= BASE / "Models"
PATH_DATA = BASE / "Data"
BASE.mkdir(exist_ok=True)
PATH_MODELO.mkdir(exist_ok=True)
PATH_DATA.mkdir(exist_ok=True)


class Red(nn.Module):
    def __init__(self,input_dim:int=128,output_dim:int=5):
        super().__init__()
        self.capa1=nn.Linear(input_dim,256)
        self.capa2=nn.Linear(256,128)
        self.capa3=nn.Linear(128,32)
        self.capa4=nn.Linear(32,output_dim)

        self.relu = nn.ReLU()

    def forward(self, x:torch.Tensor):
        x = self.relu(self.capa1(x))
        x = self.relu(self.capa2(x))
        x = self.relu(self.capa3(x))
        return self.capa4(x)

class Red2(nn.Module):
    def __init__(self,board_shape=(20,10),extra_dim=7+3*7+(10+12),actions=7):
        super().__init__()


        self.convolucional=nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, padding=1),#margenes a los lados
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten()  # 32 * 20 * 10 = 6400
        )
        self.conv_shape=6400

        self.lineal=nn.Sequential(
            nn.Linear(extra_dim,128),
            nn.ReLU(),
            nn.Linear(128,64),
            nn.ReLU()#64
        )


        self.mezcla = nn.Sequential(
            nn.Linear(self.conv_shape + 64, 2048),
            nn.ReLU(),
            nn.Dropout(0.2),  #apagar
            nn.Linear(2048,256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, actions)
        )

    def forward(self,board,piece,current,next_p,features):
        # board_c=self.convolucional(board)
        # piece_c=self.convolucional(piece)
        # imagenes = torch.cat([board, piece], dim=1)
        imagenes = self.convolucional(torch.cat([board, piece], dim=1))
        

        # print(imagenes.shape)
        features_lineales = torch.cat([current,next_p.reshape(next_p.size(0), -1), features], dim=-1)
        lineal=self.lineal(features_lineales)

        juntos=torch.cat([imagenes,lineal],dim=1)
        return self.mezcla(juntos)

def dibujar_frame(pantalla: pygame.Surface, frame: np.ndarray):
    superficie = pygame.surfarray.make_surface(np.swapaxes(frame, 0, 1))
    superficie = pygame.transform.scale(superficie, pantalla.get_size())
    pantalla.blit(superficie, (0, 0))
    pygame.display.flip()

def iniciar_ventana(ancho: int = 480, alto: int = 630) -> pygame.Surface:
    if not pygame.get_init():
        pygame.init()
    pantalla = pygame.display.get_surface()
    if pantalla is None:
        pantalla = pygame.display.set_mode((ancho, alto))
        pygame.display.set_caption("Tetris - Imitation Learning")
    return pantalla

def jugar() -> int:
    if not pygame.display.get_init() or pygame.display.get_surface() is None:
        iniciar_ventana()

    pygame.event.pump()
    #SIN LO DE ARRIBA NO SE VE 
    keys = pygame.key.get_pressed()
    if keys[pygame.K_UP] or keys[pygame.K_SPACE]:
        return 1  # ROTAR
    if keys[pygame.K_RIGHT]:
        return 2  # DERECHA
    if keys[pygame.K_LEFT]:
        return 3  # IZQUIERDA
    if keys[pygame.K_DOWN]:
        return 4  # ABAJO
    return 0      # NADA

class Modo(Enum):
    #Los valores son la beta para ver cuantas veces se toma la accion del experto y cuanto del student
    EXPERTO=1
    RED=0
    DAGGER=0.5

# def guardar_datos(modelo=None, states=None, actions=None):
#     PATH_MODELO.mkdir(parents=True, exist_ok=True)
#     PATH_DATA.mkdir(parents=True, exist_ok=True)

#     if modelo is not None:
#         torch.save(modelo.state_dict(), PATH_MODELO / "modelo.pth")

#     if states is not None and actions is not None and len(states) > 0:
#         np.savez_compressed(
#             PATH_DATA / "data.npz",
#             states=np.array(states, dtype=np.float32),
#             actions=np.array(actions, dtype=np.int64),
#         )

# def cargar_datos(modelo,device,path_modelo: Path = PATH_MODELO / "modelo.pth", path_datos: Path = PATH_DATA / "data.npz") -> tuple[list, list]:
#     states, actions = [], []

#     if path_modelo.exists():
#         modelo.load_state_dict(torch.load(path_modelo, map_location=device, weights_only=True))

#     print(path_datos)
#     if path_datos.exists():
#         datos = np.load(path_datos)
#         states = list(datos["states"])
#         actions = datos["actions"].tolist()

#     return states, actions

def guardar_datos(modelo=None, states=None, actions=None):
    PATH_MODELO.mkdir(parents=True, exist_ok=True)
    PATH_DATA.mkdir(parents=True, exist_ok=True)

    if modelo is not None:
        torch.save(modelo.state_dict(), PATH_MODELO / "modelo.pth")

    if states is not None and actions is not None and len(states) > 0:
        # Extraemos cada clave del diccionario de estados actuales
        boards = [s["board"] for s in states]
        pieces = [s["piece"] for s in states]
        currents = [s["current"] for s in states]
        nexts = [s["next"] for s in states]
        features = [s["features"] for s in states]

        np.savez_compressed(
            PATH_DATA / "data.npz",
            boards=np.array(boards, dtype=np.float32),
            pieces=np.array(pieces, dtype=np.float32),
            currents=np.array(currents, dtype=np.float32),
            nexts=np.array(nexts, dtype=np.float32),
            features=np.array(features, dtype=np.float32),
            actions=np.array(actions, dtype=np.int64),
        )

def cargar_datos(modelo, device, path_modelo: Path = PATH_MODELO / "modelo.pth", path_datos: Path = PATH_DATA / "data.npz") -> tuple[list, list]:
    states, actions = [], []

    if path_modelo.exists():
        modelo.load_state_dict(torch.load(path_modelo, map_location=device, weights_only=True))

    print(path_datos)
    if path_datos.exists():
        with np.load(path_datos) as datos:
            boards = datos["boards"]
            pieces = datos["pieces"]
            currents = datos["currents"]
            nexts = datos["nexts"]
            features = datos["features"]
            actions = datos["actions"].tolist()

            # Reconstruimos la lista de diccionarios `states` desde el archivo
            for i in range(len(actions)):
                state = {
                    "board": boards[i],
                    "piece": pieces[i],
                    "current": currents[i],
                    "next": nexts[i],
                    "features": features[i]
                }
                states.append(state)

    return states, actions


def entrenar_modelo(modelo,states,actions,device):
    if len(states)==0:
        print("No hay datos para entrenar")
        return None

    boards = torch.tensor(np.array([s["board"] for s in states], dtype=np.float32), device=device)
    # Añadimos la dimensión de canales (1 canal) requerida por la CNN si viene en 2D puro
    if boards.ndim == 3:  # (N, Alto, Ancho) -> (N, 1, Alto, Ancho)
        boards = boards.unsqueeze(1)

    pieces = torch.tensor(np.array([s["piece"] for s in states], dtype=np.float32), device=device)
    if pieces.ndim == 3:
        pieces = pieces.unsqueeze(1)


    currents = torch.tensor(np.array([s["current"] for s in states], dtype=np.float32), device=device)
    next_ps = torch.tensor(np.array([s["next"] for s in states], dtype=np.float32), device=device)
    features = torch.tensor(np.array([s["features"] for s in states], dtype=np.float32), device=device)

    # 2. Variable dependiente (acciones)
    y = torch.tensor(np.array(actions), dtype=torch.long, device=device)

    # X=torch.tensor(np.array(states),dtype=torch.float32, device=device)
    # y=torch.tensor(np.array(actions),dtype=torch.long,device=device)

    conteos = np.bincount(np.array(actions,dtype=np.int32), minlength=7)
    
    print("Ejemplos en dataset [NADA, ROT, DER, IZQ, ABAJO]:", conteos)

    #EVALUAR EN BASE SI HAY MENOS DISTRIBUCIón EN LAS CLASES
    # pesos = 1.0 / np.maximum(conteos, 1)
    # pesos = pesos / pesos.sum() * 5.0
    # class_weights = torch.tensor(pesos, dtype=torch.float32, device=device)


    optimizer = optim.Adam(modelo.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()#weight=class_weights

    modelo.train()
    epochs = 70
    batch_size = 256

    n_actions=len(actions)
    for epoch in range(epochs):
        perm = torch.randperm(n_actions, device=device) #orden aleatorio para mezlcar
        loss_total = 0.0
        aciertos = 0

        for i in range(0, n_actions,batch_size):
            indice=perm[i:i+batch_size]
            b_batch = boards[indice]
            p_batch = pieces[indice]
            c_batch = currents[indice]
            n_batch = next_ps[indice]
            f_batch = features[indice]
            y_batch = y[indice]

            optimizer.zero_grad()
            accion = modelo(b_batch, p_batch, c_batch, n_batch, f_batch)    
            loss=criterion(accion,y[indice])
            loss.backward()

            optimizer.step()
            loss_total += loss.item() * len(indice)
            aciertos += (accion.argmax(dim=1) == y[indice]).sum().item()
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"Epoch {epoch + 1:02d}/{epochs} | "
                f"Loss: {loss_total / n_actions:.4f} | "
                f"Imitation: {aciertos / n_actions:.1%}"
            )
    print("MODEL TRAINED AND SAVED")

    return modelo