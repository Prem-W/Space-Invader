# Space Invaders with an Artificial Neural Network

A Python version of the classic arcade shooter that you can play yourself or watch a neural network play.

## Features

- Player movement, shooting and enemy waves that get harder
- Collision detection and score tracking
- A neural network (8 inputs, 12 hidden, 6 actions) written with NumPy
- Training by an evolutionary algorithm

## Files

| File | Purpose |
|---|---|
| `space_invaders_ann.py` | Game, neural network and training |
| `weights.npz` | Trained network weights |

## Setup

```
pip install pygame numpy
```

## Run

```
python space_invaders_ann.py          # ANN plays
python space_invaders_ann.py human    # you play
python space_invaders_ann.py train    # retrain (overwrites weights.npz)
```

In Jupyter on your own computer, use `%run space_invaders_ann.py`.

## Controls

| Key | Action |
|---|---|
| Left / Right | Move (human mode) |
| Space | Shoot (human mode) |
| R | Restart |

## How it works

The network sees the target enemy's position, the enemy direction, the player's position, the nearest threatening bomb and whether the gun is ready. It picks one of six actions: stay, left, right, shoot, left and shoot, or right and shoot.

Training starts with 60 random networks. Each plays the same 3 games, the best 10 are kept, and new networks are made by mixing and mutating them. This repeats for 25 generations.

## Results

On 30 games not used in training, the trained network averaged a fitness (score plus a bonus for remaining lives) of 1044, compared with 197 for random networks.
