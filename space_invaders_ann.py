"""Space Invaders with an Artificial Neural Network (ANN).

  python space_invaders_ann.py          watch the ANN play
  python space_invaders_ann.py human    play yourself (arrows + space)
  python space_invaders_ann.py train    train the ANN, saves weights.npz
"""
import os
import random
import sys

import numpy as np

W, H = 600, 700
PLAYER_Y = H - 50
WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights.npz")
# Each action is (movement direction, shoot?)
ACTIONS = [(0, False), (-1, False), (1, False), (0, True), (-1, True), (1, True)]


class Game:
    """Game logic only, so training and playing use exactly the same rules."""

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.x, self.lives, self.score, self.wave = W / 2, 3, 0, 1
        self.cooldown, self.over = 0, False
        self.shots, self.bombs = [], []
        self.new_wave()

    def new_wave(self):
        top = 60 + min(self.wave - 1, 5) * 20          # later waves start lower
        self.enemies = [[80 + c * 50, top + r * 40] for r in range(4) for c in range(8)]
        self.direction = 1
        self.shots, self.bombs = [], []

    def step(self, move, shoot):
        if self.over:
            return
        self.x = min(W - 20, max(20, self.x + 6 * move))
        self.cooldown = max(0, self.cooldown - 1)
        if shoot and self.cooldown == 0:
            self.shots.append([self.x, PLAYER_Y - 20])
            self.cooldown = 18

        # Enemy formation: speeds up with each wave and as enemies die
        speed = 0.6 + 0.2 * self.wave + (32 - len(self.enemies)) * 0.03
        for e in self.enemies:
            e[0] += speed * self.direction
        if any(e[0] > W - 25 or e[0] < 25 for e in self.enemies):
            self.direction *= -1
            for e in self.enemies:
                e[0] += speed * self.direction
                e[1] += 16

        if self.rng.random() < 0.015 + 0.005 * self.wave:
            e = self.rng.choice(self.enemies)
            self.bombs.append([e[0], e[1] + 15])

        for s in self.shots:
            s[1] -= 10
        for b in self.bombs:
            b[1] += 4 + 0.3 * self.wave

        # Collision detection: player shots vs enemies
        for s in self.shots[:]:
            for e in self.enemies:
                if abs(s[0] - e[0]) < 18 and abs(s[1] - e[1]) < 16:
                    self.enemies.remove(e)
                    self.shots.remove(s)
                    self.score += 10
                    break
        self.shots = [s for s in self.shots if s[1] > 0]

        # Collision detection: enemy bombs vs player
        for b in self.bombs[:]:
            if abs(b[0] - self.x) < 22 and abs(b[1] - PLAYER_Y) < 14:
                self.bombs.remove(b)
                self.lives -= 1
        self.bombs = [b for b in self.bombs if b[1] < H]

        if self.lives <= 0 or any(e[1] > PLAYER_Y - 30 for e in self.enemies):
            self.over = True
        elif not self.enemies:
            self.score += 100
            self.wave += 1
            self.new_wave()

    def observe(self):
        """The 8 numbers the ANN sees."""
        target = min(self.enemies, key=lambda e: (-e[1], abs(e[0] - self.x)))
        near = [b for b in self.bombs if b[1] < PLAYER_Y and abs(b[0] - self.x) < 80]
        bomb = max(near, key=lambda b: b[1]) if near else None
        dx = (target[0] - self.x) / W
        return np.array([
            np.clip(dx * 8, -1, 1),
            target[1] / H,
            self.direction,
            self.x / W * 2 - 1,
            (bomb[0] - self.x) / 80 if bomb else 0.0,
            bomb[1] / H if bomb else 0.0,
            1.0 if bomb else 0.0,
            1.0 if self.cooldown == 0 else 0.0,
        ])


class ANN:
    """Feedforward network (8 -> 12 -> 6) written with NumPy only."""
    SIZES = (8, 12, 6)
    N = (8 + 1) * 12 + (12 + 1) * 6

    def __init__(self, genes):
        self.genes = genes
        i, h, o = self.SIZES
        a, b, c = i * h, i * h + h, i * h + h + h * o
        self.w1, self.b1 = genes[:a].reshape(i, h), genes[a:b]
        self.w2, self.b2 = genes[b:c].reshape(h, o), genes[c:]

    def act(self, x):
        hidden = np.tanh(x @ self.w1 + self.b1)
        return ACTIONS[int(np.argmax(hidden @ self.w2 + self.b2))]


def evaluate(genes, seeds, max_frames=3000):
    """Fitness: average score plus a small reward for lives kept."""
    net, total = ANN(genes), 0.0
    for seed in seeds:
        game = Game(seed)
        for _ in range(max_frames):
            if game.over:
                break
            game.step(*net.act(game.observe()))
        total += game.score + 20 * max(game.lives, 0)
    return total / len(seeds)


def train(generations=25, size=60, elite=10):
    """Evolutionary training: keep the best networks, mutate them, repeat."""
    rng = np.random.default_rng(1)
    population = [rng.normal(0, 1, ANN.N) for _ in range(size)]
    for gen in range(1, generations + 1):
        seeds = [gen * 10 + k for k in range(3)]       # same games for everyone
        scores = [evaluate(g, seeds) for g in population]
        order = np.argsort(scores)[::-1]
        parents = [population[i] for i in order[:elite]]
        print(f"gen {gen:2d}  best {scores[order[0]]:6.0f}  avg {np.mean(scores):6.0f}", flush=True)
        np.savez(WEIGHTS, genes=parents[0])
        children = []
        while len(children) < size - elite:
            a, b = rng.choice(elite, 2, replace=False)
            child = np.where(rng.random(ANN.N) < 0.5, parents[a], parents[b])
            child = child + rng.normal(0, 0.3, ANN.N) * (rng.random(ANN.N) < 0.2)
            children.append(child)
        population = parents + children


def play(human=False, max_frames=None):
    import pygame

    if not human and not os.path.exists(WEIGHTS):
        sys.exit("No weights.npz found. Run: python space_invaders_ann.py train")
    net = None if human else ANN(np.load(WEIGHTS)["genes"])

    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Space Invaders - " + ("Human" if human else "ANN"))
    font, clock = pygame.font.Font(None, 30), pygame.time.Clock()
    game, frames = Game(), 0

    while max_frames is None or frames < max_frames:
        frames += 1
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                game = Game()

        if human:
            keys = pygame.key.get_pressed()
            game.step(keys[pygame.K_RIGHT] - keys[pygame.K_LEFT], keys[pygame.K_SPACE])
        else:
            game.step(*net.act(game.observe()))

        screen.fill((5, 5, 20))
        for x, y in game.enemies:
            pygame.draw.rect(screen, (120, 255, 120), (x - 16, y - 10, 32, 20), border_radius=6)
        for x, y in game.shots:
            pygame.draw.rect(screen, (0, 220, 255), (x - 2, y - 6, 4, 12))
        for x, y in game.bombs:
            pygame.draw.rect(screen, (255, 170, 0), (x - 3, y - 6, 6, 12))
        pygame.draw.polygon(screen, (80, 160, 255), [
            (game.x, PLAYER_Y - 18), (game.x - 22, PLAYER_Y + 10), (game.x + 22, PLAYER_Y + 10)])
        hud = f"Score {game.score}   Wave {game.wave}   Lives {max(game.lives, 0)}"
        screen.blit(font.render(hud, True, (255, 255, 255)), (12, 12))
        if game.over:
            msg = font.render("GAME OVER - press R to restart", True, (255, 80, 80))
            screen.blit(msg, msg.get_rect(center=(W / 2, H / 2)))
        pygame.display.flip()
        clock.tick(60)
    pygame.quit()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "ai"
    if mode == "train":
        train()
    else:
        play(human=mode == "human")
