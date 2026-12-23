"""Night Shift: isometric warehouse survival, using the original four AI modules."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import random

import pygame

from environment import WarehouseEnv
from fuzzy_system import PriorityFuzzySystem
from pathfinding import astar, bfs, build_distance_matrix
from genetic_algorithm import run_ga
import night_shift_charts as charts

# Hallmark direction: original industrial survival game, muted concrete and timber.
P = {
    "void": "#101613", "panel": "#1c2420", "line": "#37443a",
    "paper": "#eee6cf", "muted": "#a6ad9b", "gold": "#e0b36c",
    "red": "#ca6555", "green": "#8fb87b", "floor": "#656b5e",
    "floor_alt": "#6e7465", "slip": "#546c70", "debris": "#80755c",
    "edge": "#454e43", "wall": "#555d51", "wall_top": "#858b77",
    "dark": "#28302c", "wood": "#a87749", "wood_dark": "#64472f",
    "box": "#c09a62", "shadow": "#181e1a", "skin": "#d9aa83",
    "coat": "#687c9b", "zombie": "#a5b678", "zcoat": "#6d594a",
    "white": "#faf0d8", "route": "#e3b768",
}
WIDTH, HEIGHT = 1280, 800
ORIGIN = (450, 162)
TW, TH = 26, 14
WINDOWS = [(0, 3), (0, 11), (3, 15), (11, 15),
           (15, 12), (15, 4), (11, 0), (3, 0)]


@dataclass
class Barricade:
    pos: tuple[int, int]
    hp: int = 3


@dataclass
class Zombie:
    window: int
    pos: tuple[int, int]
    inside: bool = False
    hp: int = 2


def iso(pos, lift=0):
    r, c = pos
    return (round(ORIGIN[0] + (c-r)*TW), round(ORIGIN[1] + (c+r)*TH-lift))


def distance(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])


class NightShift:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Smart Warehouse | Night Shift")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("segoeui", 17)
        self.small = pygame.font.SysFont("segoeui", 14)
        self.bold = pygame.font.SysFont("segoeui", 20, bold=True)
        self.title = pygame.font.SysFont("segoeui", 35, bold=True)
        original, _ = WarehouseEnv.from_json(Path(__file__).with_name("config.json"))
        self.env = WarehouseEnv(original.grid, (7, 7), [], "Night Shift")
        self.fuzzy = PriorityFuzzySystem()
        self.mode = "Manual"
        self.algorithm = "astar"
        self.show_route = True
        self.analytics = False
        self.chart_page = 'Ringkasan'
        self.chart_surface = None
        self.chart_message = ''
        self.fuzzy_override = False
        self.reset()

    def reset(self):
        self.player = self.env.start
        self.windows = [Barricade(p, hp) for p, hp in zip(WINDOWS, [0, 2, 3, 1, 3, 0, 2, 3])]
        self.zombies = []
        self.health = 100
        self.wave = 1
        self.wave_time = 0
        self.spawn_timer = 0
        self.action_timer = 0
        self.enemy_timer = 0
        self.plan_timer = 0
        self.repaired = 0
        self.kills = 0
        self.paused = True
        self.game_over = False
        self.message = "Tekan Enter untuk mulai bertahan."
        self.rng = random.Random(40)
        self.path = []
        self.target = None
        self.fuzzy_override = False
        self.plan()

    def spawn(self):
        # Zombies remain outside their assigned opening until the boards break.
        counts = [sum(z.window == i and not z.inside for z in self.zombies) for i in range(8)]
        index = self.rng.choice([i for i, count in enumerate(counts) if count == min(counts)])
        self.zombies.append(Zombie(index, WINDOWS[index]))

    def plan(self):
        scores = []
        self.fuzzy_inputs = []
        for i, w in enumerate(self.windows):
            attackers = sum(z.window == i and not z.inside for z in self.zombies)
            deadline = max(0, min(24, 8*w.hp/(max(attackers, 1))))
            threat = min(10, (3-w.hp)*2.3 + attackers*2)
            if self.fuzzy_override:
                deadline, threat = (0, 10) if i in (0, 7, 6) else (24, 0)
            self.fuzzy_inputs.append((deadline, threat))
            scores.append(self.fuzzy.evaluate(deadline, threat)[0])
        self.scores = scores
        nodes = [self.player] + WINDOWS
        matrix, _ = build_distance_matrix(self.env, nodes, self.algorithm)
        self.matrix = matrix
        self.ga = run_ga(matrix, scores, alpha=0.6, population_size=36, generations=45)
        self.order = self.ga.best_order
        self.target = next((i for i in self.order if self.windows[i].hp < 3), self.order[0])
        goal = WINDOWS[self.target]
        # Both search algorithms are executed on the same start/goal for live comparison.
        self.a_result = astar(self.env, self.player, goal)
        self.b_result = bfs(self.env, self.player, goal)
        self.path = list((self.a_result if self.algorithm == "astar" else self.b_result).path[1:])
        self.plan_timer = 2.0

    def move(self, dr, dc):
        destination = (self.player[0]+dr, self.player[1]+dc)
        if self.env.is_walkable(destination):
            self.player = destination
            self.action_timer = 0.12 + self.env.step_cost(destination)*0.035

    def repair(self):
        nearby = [w for w in self.windows if distance(w.pos, self.player) <= 1 and w.hp < 3]
        if nearby:
            window = min(nearby, key=lambda w: (distance(w.pos,self.player), w.hp))
            window.hp += 1
            self.repaired += 1
            self.action_timer = .32
            self.message = f"Jendela {self.windows.index(window)+1} diperkuat."
            return True
        return False

    def attack(self):
        nearby = [z for z in self.zombies if z.inside and distance(z.pos,self.player) <= 1]
        if nearby:
            zombie = min(nearby, key=lambda z: distance(z.pos,self.player))
            zombie.hp -= 1
            if zombie.hp == 0:
                self.zombies.remove(zombie)
                self.kills += 1
            self.action_timer = .26
            return True
        return False

    def enemy_step(self):
        for z in self.zombies[:]:
            if not z.inside:
                w = self.windows[z.window]
                if w.hp:
                    w.hp -= 1
                else:
                    z.inside = True
                    self.message = f"Zombie menembus jendela {z.window+1}!"
                continue
            if distance(z.pos, self.player) <= 1:
                self.health = max(0, self.health - 4)
            else:
                path = astar(self.env, z.pos, self.player).path
                if len(path) > 1:
                    z.pos = path[1]
        if self.health == 0:
            self.game_over = True
            self.paused = True
            self.message = "Kamu tumbang. Tekan R untuk mengulang."

    def update(self, dt):
        if self.paused:
            return
        self.wave_time += dt
        if self.wave_time >= 40:
            self.wave += 1
            self.wave_time = 0
            self.message = f"Gelombang {self.wave}: serangan makin cepat."
        self.spawn_timer -= dt
        self.enemy_timer -= dt
        self.plan_timer -= dt
        self.action_timer = max(0, self.action_timer-dt)
        if self.spawn_timer <= 0:
            if len(self.zombies) < 28:
                self.spawn()
            self.spawn_timer = max(1.8, 7.5 - self.wave*.7)
        if self.enemy_timer <= 0:
            self.enemy_step()
            self.enemy_timer = max(.65, 2.1 - self.wave*.13)
        if self.paused:
            return
        if self.plan_timer <= 0:
            self.plan()
        if self.action_timer > 0:
            return
        if self.mode == "AI Auto":
            if self.attack():
                return
            if self.repair():
                return
            if self.path:
                nxt = self.path.pop(0)
                self.move(nxt[0]-self.player[0], nxt[1]-self.player[1])
            return
        keys = pygame.key.get_pressed()
        for key, direction in [(pygame.K_w, (-1,0)), (pygame.K_s,(1,0)),
                               (pygame.K_a,(0,-1)), (pygame.K_d,(0,1)),
                               (pygame.K_UP,(-1,0)), (pygame.K_DOWN,(1,0)),
                               (pygame.K_LEFT,(0,-1)), (pygame.K_RIGHT,(0,1))]:
            if keys[key]:
                self.move(*direction)
                break
        if keys[pygame.K_e]:
            self.repair()
        elif keys[pygame.K_SPACE]:
            self.attack()

    def text(self, value, x, y, font=None, color="paper"):
        self.screen.blit((font or self.font).render(str(value), True, P[color]), (x,y))

    def rect(self, color, rect, width=0):
        pygame.draw.rect(self.screen, P[color], rect, width)

    def poly(self, color, points, width=0):
        pygame.draw.polygon(self.screen, P[color], points, width)

    def line(self, color, a, b, width=1):
        pygame.draw.line(self.screen, P[color], a, b, width)

    def tile(self, pos, color):
        x,y = iso(pos)
        pts = [(x,y-TH),(x+TW,y),(x,y+TH),(x-TW,y)]
        self.poly(color,pts)
        self.poly("edge",pts,1)

    def block(self, pos, height, top, side, front, radius=1):
        x,y = iso(pos)
        w,h = round(TW*radius),round(TH*radius)
        a,b,c,d = (x,y-h),(x+w,y),(x,y+h),(x-w,y)
        raised = [(px,py-height) for px,py in (a,b,c,d)]
        aa,bb,cc,dd = raised
        self.poly(side,[d,c,cc,dd])
        self.poly(front,[c,b,bb,cc])
        self.poly(top,raised)
        self.poly("dark",raised,1)

    def rack(self, pos):
        self.block(pos, 30, "wood", "wood_dark", "wood_dark", .83)
        x,y = iso(pos)
        self.line("box",(x-20,y-17),(x,y-6),3)
        self.line("box",(x,y-6),(x+20,y-17),3)
        self.line("wood_dark",(x,y-44),(x,y-30),2)
        self.line("wood_dark",(x-12,y-36),(x+13,y-23),2)

    def person(self, pos, zombie=False, shift=0):
        x,y = iso(pos)
        x += shift
        pygame.draw.ellipse(self.screen,P["shadow"],(x-9,y-5,18,8))
        self.rect("dark",(x-5,y-13,4,13))
        self.rect("dark",(x+2,y-12,4,12))
        coat = "zcoat" if zombie else "coat"
        skin = "zombie" if zombie else "skin"
        self.rect(coat,(x-7,y-29,14,17))
        self.rect(skin,(x-10,y-27,4,13))
        self.rect(skin,(x+7,y-27,4,10))
        self.rect(skin,(x-5,y-40,10,11))
        self.rect("dark",(x-5,y-40,10,3))
        if not zombie:
            self.rect("gold",(x+6,y-21,8,3))
        else:
            self.rect("dark",(x-3,y-35,2,2))
            self.rect("dark",(x+2,y-35,2,2))

    def outside(self, pos):
        r,c=pos
        return (r-1 if r==0 else r+1 if r==15 else r,
                c-1 if c==0 else c+1 if c==15 else c)

    def draw_window(self,i):
        w=self.windows[i]
        outside=self.outside(w.pos)
        x,y=iso(((outside[0]+w.pos[0])/2,(outside[1]+w.pos[1])/2))
        s=1 if w.pos[0] in (0,15) else -1
        left=(x-19,y-10*s)
        right=(x+19,y+10*s)
        self.line("wall_top",(left[0],left[1]-35),(right[0],right[1]-35),4)
        for px,py in (left,right):
            self.line("wall",(px,py),(px,py-36),5)
        for j in range(w.hp):
            offset=8+j*10
            self.line("wood_dark",(left[0],left[1]-offset),(right[0],right[1]-offset),7)
            self.line("wood",(left[0],left[1]-offset-2),(right[0],right[1]-offset-2),4)
        self.rect("dark",(x-15,y-55,30,16))
        self.text(f"{i+1}",x-10,y-56,self.small,"red" if w.hp==0 else "gold")

    def wall(self, pos, dr, dc, height):
        x,y=iso(pos)
        mx=x+TW*(dc-dr)//2
        my=y+TH*(dr+dc)//2
        vx=TW*(dc+dr)//2
        vy=-TH*(dc-dr)//2
        a,b=(mx-vx,my-vy),(mx+vx,my+vy)
        self.poly("wall",[a,b,(b[0],b[1]-height),(a[0],a[1]-height)])
        self.line("wall_top",(a[0],a[1]-height),(b[0],b[1]-height),3)
        self.line("dark",a,b,2)

    def draw_map(self):
        # Yard and warehouse use the same isometric projection.
        for r in range(-2,18):
            for c in range(-2,18):
                if not self.env.in_bounds((r,c)):
                    self.tile((r,c),"dark" if (r+c)%2 else "shadow")
        for r in range(16):
            for c in range(16):
                cost=self.env.grid[r][c]
                color="slip" if cost==5 else "debris" if cost==3 else "floor" if (r+c)%2 else "floor_alt"
                self.tile((r,c),color)
        if self.show_route and self.path:
            points=[iso(self.player)]+[iso(p) for p in self.path]
            pygame.draw.lines(self.screen,P["route"],False,points,3)
        for c in range(16):
            if (0,c) not in WINDOWS:
                self.wall((0,c),-1,0,45)
        for r in range(16):
            if (r,0) not in WINDOWS:
                self.wall((r,0),0,-1,45)
        entities=[]
        for r in range(16):
            for c in range(16):
                if self.env.grid[r][c]<0:
                    entities.append((r+c,0,(r,c)))
        for i,w in enumerate(self.windows):
            entities.append((sum(w.pos),1,i))
        for i,z in enumerate(self.zombies):
            p=z.pos if z.inside else self.outside(z.pos)
            entities.append((sum(p),2,i))
        entities.append((sum(self.player),3,0))
        for _,kind,value in sorted(entities):
            if kind==0:
                self.rack(value)
            elif kind==1:
                self.draw_window(value)
            elif kind==2:
                z=self.zombies[value]
                self.person(z.pos if z.inside else self.outside(z.pos),True,(value%3-1)*6)
            else:
                self.person(self.player)
        # Cutaway front walls keep the player's interior view unobstructed.
        for c in range(16):
            if (15,c) not in WINDOWS:
                self.wall((15,c),1,0,9)
        for r in range(16):
            if (r,15) not in WINDOWS:
                self.wall((r,15),0,1,9)
    def button(self,x,y,w,label,selected=False):
        rect=pygame.Rect(x,y,w,34)
        self.rect("wood_dark" if selected else "dark",rect)
        self.rect("gold" if selected else "line",rect,1)
        text=self.font.render(label,True,P["paper"])
        self.screen.blit(text,text.get_rect(center=rect.center))
        return rect

    def open_analytics(self):
        if self.analytics:
            self.analytics = False
            self.paused = self.saved_pause
            return
        self.saved_pause = self.paused
        self.paused = True
        self.analytics = True
        self.plan()
        self.chart_message = "Snapshot perencanaan terkini. Simulasi dijeda."
        self.chart_surface = charts.render(self, self.chart_page)

    def analytics_action(self, action):
        if action in charts.PAGES:
            self.chart_page = action
            self.chart_surface = charts.render(self, self.chart_page)
        elif action == "back":
            self.open_analytics()
        elif action == "fuzzy":
            self.fuzzy_override = not self.fuzzy_override
            self.plan()
            self.chart_surface = charts.render(self, self.chart_page)
            self.chart_message = "Skenario ancaman tinggi J1, J7, J8 aktif." if self.fuzzy_override else "Skenario kondisi game aktif."
        elif action in ("export", "experiment"):
            self.chart_message = "Sedang menghasilkan diagram..."
            self.draw_analytics()
            try:
                path = charts.export(self) if action == "export" else charts.experiments(self)
                self.chart_message = f"Disimpan: outputs/night_shift/{path.name}"
            except (OSError, RuntimeError, ValueError) as error:
                self.chart_message = f"Ekspor gagal: {error}"

    def draw_analytics(self):
        self.screen.fill(P["void"])
        self.text("Analisis algoritma", 24, 12, self.title)
        self.text(f"Gelombang {self.wave} | {self.mode} | pencarian menuju J{self.target+1}", 25, 58,self.small,"muted")
        self.buttons = {}
        for i, label in enumerate(charts.PAGES):
            self.buttons[label] = self.button(24+i*178, 88, 168, label, self.chart_page==label)
        self.buttons["fuzzy"] = self.button(744,88,160,"Skenario [F]",self.fuzzy_override)
        self.buttons["export"] = self.button(914,88,166,"Ekspor [X]")
        self.buttons["back"] = self.button(1090,88,166,"Kembali [G]")
        if self.chart_surface:
            self.screen.blit(pygame.transform.smoothscale(self.chart_surface,(1240,590)),(20,128))
        self.buttons["experiment"] = self.button(24,748,210,"Jalankan uji [T]")
        self.text(self.chart_message,250,755,self.font,"gold")
        pygame.display.flip()

    def draw(self):
        if self.analytics:
            self.draw_analytics()
            return
        self.screen.fill(P["void"])
        self.text("Night Shift",24,14,self.title)
        self.text("Smart Warehouse / Survival",26,57,self.small,"muted")
        self.text(f"Gelombang {self.wave}   |   {int(40-self.wave_time):02d} dtk",596,24,self.bold,"gold")
        self.draw_map()
        self.rect("panel",(0,684,900,116))
        self.line("line",(0,684),(900,684))
        self.text("Kesehatan",25,699,self.small,"muted")
        self.rect("dark",(25,722,180,12))
        self.rect("green" if self.health>35 else "red",(25,722,round(180*self.health/100),12))
        self.text(f"{self.health}%   |   {self.kills} zombie dikalahkan   |   {self.repaired} papan terpasang",225,712)
        self.text(self.message,25,754,self.font,"gold")
        self.rect("panel",(900,0,380,800))
        self.line("line",(900,0),(900,800))
        self.text("Pos komando",920,24,self.bold)
        self.buttons={}
        self.buttons["Manual"]=self.button(920,62,164,"Manual [M]",self.mode=="Manual")
        self.buttons["AI Auto"]=self.button(1092,62,164,"AI Auto [I]",self.mode=="AI Auto")
        self.buttons["astar"]=self.button(920,105,164,"A* [1]",self.algorithm=="astar")
        self.buttons["bfs"]=self.button(1092,105,164,"BFS [2]",self.algorithm=="bfs")
        self.buttons["pause"]=self.button(920,148,164,"Lanjut [Enter]" if self.paused else "Jeda [Enter]")
        self.buttons["reset"]=self.button(1092,148,164,"Ulang [R]")
        self.buttons["analytics"]=self.button(700,700,175,"Diagram AI [G]")
        self.text("Jendela / prioritas Fuzzy",920,202,self.bold)
        self.text("No.     Papan                  Skor        Ancaman",920,237,self.small,"muted")
        for i,w in enumerate(self.windows):
            yy=262+i*29
            color="red" if w.hp==0 else "gold" if w.hp<3 else "green"
            self.text(f"{i+1:02d}",924,yy,self.small)
            for j in range(3):
                self.rect(color if j<w.hp else "dark",(971+j*17,yy+4,13,10))
                self.rect("line",(971+j*17,yy+4,13,10),1)
            self.text(f"{self.scores[i]:.1f}",1042,yy,self.small)
            self.text(str(sum(z.window==i and not z.inside for z in self.zombies)),1180,yy,self.small,color)
        self.line("line",(920,503),(1256,503))
        self.text("Rute genetic algorithm",920,514,self.bold)
        self.text("  ".join(str(i+1) for i in self.order),920,549,self.font,"gold")
        self.text(f"Objektif {self.ga.best_objective:.1f}  |  {len(self.ga.history_best)} generasi",920,575,self.small,"muted")
        self.text("Pencarian menuju jendela "+str(self.target+1),920,610,self.bold)
        self.text("Algoritma        Biaya       Langkah       Node",920,645,self.small,"muted")
        for yy,res in [(668,self.a_result),(695,self.b_result)]:
            self.text(res.algorithm,920,yy,self.font,"gold" if res.algorithm==("A*" if self.algorithm=="astar" else "BFS") else "paper")
            self.text(res.cost,1015,yy)
            self.text(res.steps,1103,yy)
            self.text(res.expanded,1200,yy)
        self.text("WASD / panah: jalan    E: pasang papan",920,742,self.small,"muted")
        self.text("Space: pukul    P: tampilkan rute",920,762,self.small,"muted")
        if self.paused:
            self.rect("panel",(265,310,370,105))
            self.rect("line",(265,310,370,105),1)
            self.text("Game over" if self.game_over else "Night Shift",285,324,self.title)
            self.text("R untuk ulang" if self.game_over else "Enter untuk mulai / lanjut",285,377,self.font,"gold")
        pygame.display.flip()

    def command(self,action):
        if self.analytics:
            self.analytics_action(action)
            return
        if action == "analytics":
            self.open_analytics()
            return
        if action in ("Manual","AI Auto"):
            self.mode=action
            self.plan()
        elif action in ("astar","bfs"):
            self.algorithm=action
            self.plan()
        elif action=="pause" and not self.game_over:
            self.paused=not self.paused
        elif action=="reset":
            self.reset()

    def run(self):
        mapping={pygame.K_m:"Manual",pygame.K_i:"AI Auto",pygame.K_1:"astar",
                 pygame.K_2:"bfs",pygame.K_RETURN:"pause",pygame.K_r:"reset"}
        running=True
        while running:
            for event in pygame.event.get():
                if event.type==pygame.QUIT:
                    running=False
                elif event.type==pygame.KEYDOWN:
                    if event.key==pygame.K_ESCAPE:
                        running=False
                    elif event.key == pygame.K_g:
                        self.open_analytics()
                    elif self.analytics:
                        actions={pygame.K_x:"export",pygame.K_t:"experiment",pygame.K_f:"fuzzy"}
                        if event.key in actions:
                            self.analytics_action(actions[event.key])
                    elif event.key in mapping:
                        self.command(mapping[event.key])
                    elif event.key==pygame.K_p:
                        self.show_route=not self.show_route
                elif event.type==pygame.MOUSEBUTTONDOWN and event.button==1:
                    for action,rect in getattr(self,"buttons",{}).items():
                        if rect.collidepoint(event.pos):
                            self.command(action)
                            break
            self.update(min(self.clock.tick(60)/1000,.1))
            self.draw()
        pygame.quit()


if __name__=="__main__":
    NightShift().run()


