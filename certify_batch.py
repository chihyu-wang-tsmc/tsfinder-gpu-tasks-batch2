"""用 DFT 算一批新反應：每個反應的兩端，和它的每個過渡態候選。

在 tsfinder 資料夾裡執行，KIT 是這個檔案所在的資料夾：

    python KIT/certify_batch.py --check           核對檔案，不做 DFT，幾秒鐘
    python KIT/certify_batch.py qm10 qm09         依序算這幾個反應，用一張顯示卡；每個反應先算兩端，再算候選
    python KIT/certify_batch.py qm10_s0           只算其中一項；兩端那一項叫 qm10_ends
    python KIT/certify_batch.py --list            每一項算到哪裡、結果是什麼

中斷了就再執行同一行。每次受力和曲率都存在 out/<項目>/store/，算過的不會重算。

**候選**的算法和第一批的 certify_one.py 相同：DFT 設定、精修、數虛頻、往兩側各推 0.30 Å 再放鬆，都和
`tsfind certify --irc always` 一樣，再加四點，前三點第一批也有：

  1. 只算指定的項目，所以每張顯示卡可以各跑各的。
  2. 虛頻很弱時，受力小不代表已經在頂點。離頂點超過 0.10 Å 就先走到頂點，再數一次虛頻，最多走三輪。
  3. tsfind 放鬆到 fmax 0.006 就停。這裡停下來的結構如果還不是反應物或產物，就繼續放鬆，一側最多 300 步。
  4. 分子會轉動的部分常常多出和反應無關的虛頻。數到 2 到 5 個時，先固定四根變化的鍵，把多出來的方向推開、其他部分放鬆，
     再精修、再數一次，最多兩輪。沒有變少、一個都不剩（已經在谷底），或四根鍵有一根變了超過 0.35 Å（已經離開
     原來的過渡態），就維持原來的結果。
     推開前的數字留在 result.json 的 before_push。

判定規則事先定好：剛好 1 個虛頻，而且一側是反應物側、另一側是產物側，才算通過。第一批只有反應物側包含「氧已經靠到
矽旁邊」的結構；這一批有 Si–N 鍵，換好鍵以後氮常常還靠在矽旁邊，所以產物側也照同樣的標準算。

**兩端**是新加的。`tsfind endpoints` 從反應式憑空搭結構，這裡從模型（eSEN）放鬆好的結構開始，用 DFT 再放鬆：
分開的每個分子，和靠在一起的兩端。標準比 tsfind 嚴：受力要小於 0.0005 Ha/Å（tsfind 是 0.005），因為分子很軟的時候，
受力 0.002 就停會高估 0.015 eV。
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
import traceback
from functools import lru_cache
from pathlib import Path

import numpy as np

try:
    import tsfind  # noqa: F401
except ImportError:
    sys.path.insert(0, os.getcwd())

HERE = Path(__file__).resolve().parent
LEVEL = dict(functional="wb97x", basis="6-311+g(d,p)", disp="d3bj", df=True)      # what the project certifies at
FMAX, REFINE_STEPS = 0.005, 12                  # the acceptance rule of tsfind.certify.accept
OFFSET, ROUNDS = 0.10, 3                        # A from the top that still counts as on it; rounds of walk()
SIDE_STEP, SIDE_FMAX = 0.30, 0.006              # as in tsfind.certify.irc
SIDE_TIGHT, SIDE_REST, SIDE_STEPS = 0.002, 0.0002, 300
NEAR, APART = 0.10, 0.50                        # A, and
BONDED, INTACT, OPEN = 1.25, 1.10, 1.30         # multiples of the summed covalent radii; see side_of()
SETTLED, TO_GAIN, SETTLE_STEPS = 0.0005, 0.0003, 60   # Ha/A; eV the quadratic model still sees below; steps
PUSHES, MOST_MODES, PUSH, SPRING = 2, 5, 0.25, 1.0     # rounds; imaginary modes still worth it; A; Ha/A^2 on the four bonds
FAR = 0.35                                      # A; a changing bond that moved more in a push belongs to another transition state
BINDING = (-0.6, 0.05)                          # eV, the window of tsfind.endpoints
ODD_ENERGY, SAME_ENERGY = 0.50, 0.01            # eV from the published reaction energy, and from our own: look again
SIDES = {"reactant": "是反應物", "reactant_adduct": "在反應物側（氧已經靠到矽旁邊，鍵還沒換）",
         "product": "是產物", "product_adduct": "在產物側（鍵已經換好，離開的那一端還靠在矽旁邊）",
         None: "還不是反應物側，也不是產物側"}
CM = 521.47                                     # sqrt(eV / A^2 / amu) -> cm^-1


class Arrived(Exception):
    """A side has come to one of the two ends; there is nothing left to follow."""


# --- the candidate and the two ends it should connect ------------------------------------------

def lengths(job, x):
    p = np.asarray(x, float).reshape(-1, 3)
    return [float(np.linalg.norm(p[a - 1] - p[b - 1])) for a, b in job["rx"].changing]


def bonded(rx, x):
    """Every pair of atoms closer than 1.25 times the sum of their covalent radii."""
    p = np.asarray(x, float).reshape(-1, 3)
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    return {frozenset((i, j)) for i in range(1, len(p) + 1) for j in range(i + 1, len(p) + 1)
            if d[i - 1, j - 1] < BONDED * rx.bond_scale((i, j))}


def side_of(job, x):
    """Where this structure is: 'reactant', 'reactant_adduct', 'product_adduct', 'product' or None.

    At either end the two bonds that exist must be within 0.10 A of the known end, the two that do not must be at least
    0.50 A longer than at the end where they do, and every pair of atoms must be bonded as that end says. An adduct is
    an end with the other partner still leaning on the silicon: both bonds that should exist are intact (below 1.10
    times the covalent sum) and at least one of the other two is wide open (above 1.30 times).
    tsfind's own test (_side_class) is much looser: a transition state can pass it as "reactant".
    """
    rx, d, k = job["rx"], lengths(job, x), len(job["rx"].breaking)
    broken, formed = range(k), range(k, len(d))
    scale, pairs = [rx.bond_scale(pair) for pair in rx.changing], bonded(rx, x)
    for end, other, kept, gone in (("reactant", "product", broken, formed), ("product", "reactant", formed, broken)):
        here, there = job["ends"][end], job["ends"][other]
        wrong = (pairs ^ job["bonds"][end]) - job["across"]
        if (all(abs(d[i] - here[i]) <= NEAR for i in kept) and all(d[i] >= there[i] + APART for i in gone)
                and not wrong):
            return end
        if (all(d[i] < INTACT * scale[i] for i in kept) and any(d[i] > OPEN * scale[i] for i in gone)
                and not wrong - {frozenset(rx.changing[i]) for i in gone}):
            return f"{end}_adduct"
    return None


@lru_cache
def reactions():
    """The reactions of this kit by name, as tsfinder reads them from their mapped SMILES."""
    from tsfind.reactions import reaction_from_smiles

    entries = json.loads((HERE / "reactions.json").read_text(encoding="utf-8"))["reactions"]
    return {name: reaction_from_smiles(name, entry["smiles"], metadata=entry) for name, entry in entries.items()}


def items():
    """What there is to compute for each reaction, in order: its two ends, then its candidates."""
    files = sorted(p.stem for p in (HERE / "candidates").glob("*.xyz"))
    return {name: [f"{name}_ends", *(f for f in files if f.split("_")[0] == name)] for name in reactions()}


def load(item):
    """One item with its reaction and the ends that go with it. Files only; raises ValueError if they disagree."""
    from tsfind.geometry import read_xyz
    from tsfind.reactions import _bond_map
    from tsfind.surfaces import REFERENCE_LEVEL

    if REFERENCE_LEVEL != LEVEL:
        raise ValueError(f"這份 tsfinder 的 DFT 設定是 {REFERENCE_LEVEL}，不是現在用的 {LEVEL}，請先換成 master")

    rx = reactions()[item.split("_")[0]]
    saved = np.load(HERE / "ends" / f"{rx.name}.npz")       # relaxed on the model: each end whole, each molecule alone
    parts = {key[:-2]: {what: saved[f"{key[:-2]}_{what}"] for what in ("atoms", "x", "H")}
             for key in saved.files if key.endswith("_x")}
    known = {end: parts[end]["x"] for end in ("reactant", "product")}
    job = dict(name=item, rx=rx, parts=parts, zero={},
               labels=["-".join(f"{rx.symbols[i - 1]}{i}" for i in pair) for pair in rx.changing],
               bonds={end: set(_bond_map(side)[0]) for end, side in zip(known, rx.smiles.split(">>"))})
    job["ends"] = {end: lengths(job, y) for end, y in known.items()}
    # Close at an endpoint without a bond between them: the two silicon atoms across a four-membered ring.
    job["across"] = set().union(*(bonded(rx, y) - job["bonds"][end] for end, y in known.items()))
    for end, y in known.items():
        if side_of(job, y) != end:
            raise ValueError(f"{rx.name}：附的 {end} 沒有被認出來")
        alone = sorted(i for label, p in parts.items() if label.startswith(f"{end}_") for i in p["atoms"])
        if alone and alone != list(range(1, rx.n_atoms + 1)):
            raise ValueError(f"{rx.name}：{end} 拆開的分子湊不成一整個")
    if item.endswith("_ends"):
        return job

    symbols, x = read_xyz(HERE / "candidates" / f"{item}.xyz")
    if tuple(symbols) != tuple(rx.symbols):
        raise ValueError(f"{item}：原子的種類或順序和 {rx.name} 不同")
    odd = (bonded(rx, x) ^ job["bonds"]["reactant"]) - {frozenset(p) for p in rx.changing} - job["across"]
    if len(odd) > 2:                            # one bond may well be off in a bad guess; many mean mixed-up atoms
        raise ValueError(f"{item}：有 {len(odd)} 對原子的鍵和反應物不同，順序可能錯了")
    job.update(x=x, odd=["-".join(f"{rx.symbols[i - 1]}{i}" for i in sorted(pair)) for pair in odd])
    return job


# --- DFT, remembered on disk -------------------------------------------------------------------

def dft_surface(symbols):
    from tsfind.surfaces import make_surface

    return make_surface("dft", symbols)


def above(job, E):
    """eV above the two references: both reactants close together, and far apart. None until the ends are done."""
    from tsfind.geometry import EV

    return {f"barrier_vs_{which}_eV": (E - job["zero"][which]) * EV if which in job["zero"] else None
            for which in ("complex", "apart")}


class Stored:
    """A surface that writes every result to disk and reads it back when the same structure is asked for again."""

    def __init__(self, symbols, level, folder, note, count):
        self.raw, self.folder, self.note, self.count = dft_surface(symbols), folder, note, count
        self.salt = (json.dumps(level, sort_keys=True) + " ".join(symbols)).encode()
        folder.mkdir(parents=True, exist_ok=True)

    def _file(self, kind, x):
        # Rounded to 1e-9 A, so that a run picked up on another kind of CPU still finds what is stored; + 0.0 drops -0.
        same = (np.round(np.asarray(x, float), 9) + 0.0).tobytes()
        return self.folder / f"{kind}_{hashlib.sha1(self.salt + same).hexdigest()[:20]}.npz"

    @staticmethod
    def _save(path, **data):                    # never leave a half-written file behind
        part = path.with_name(path.stem + ".part.npz")
        np.savez(part, **data)
        os.replace(part, path)

    def _get(self, x):
        path = self._file("gradient", x)
        if path.exists():
            self.count["reused"] += 1
            d = np.load(path)
            return float(d["e"]), d["g"]
        t = time.time()
        e, g = float(self.raw.energy(x)), np.asarray(self.raw.gradient(x), float).reshape(-1)
        self._save(path, x=np.asarray(x, float), e=e, g=g)
        self.count["gradients"] += 1
        self.count["gradient_s"] += time.time() - t
        return e, g

    def energy(self, x):
        return self._get(x)[0]

    def gradient(self, x):
        return self._get(x)[1].copy()

    def hessian(self, x):
        path = self._file("hessian", x)
        if path.exists():
            self.count["reused"] += 1
            return np.load(path)["H"]
        self.note("  算曲率…")
        t = time.time()
        H = np.asarray(self.raw.hessian(x), float)
        self._save(path, x=np.asarray(x, float), H=H)
        self.count["hessians"] += 1
        self.count["hessian_s"] += time.time() - t
        self.note(f"  曲率算完，{time.time() - t:.0f} 秒")
        return H


# --- the top of the ridge ----------------------------------------------------------------------

def largest_force(g):
    return float(np.linalg.norm(np.asarray(g).reshape(-1, 3), axis=1).max())


def walk(pes, x, note, most=12, flat=0.004, near=0.03, damp=0.02, trust=0.30):
    """Walk from x to the top of the ridge beside it: up along the reaction mode, down along the others.

    One exact Hessian at the start, Bofill updates from the gradients after that. The step along the mode goes all the
    way to where the slope is zero, at most `trust`. The other modes are only relaxed, damped, while the force is above
    `flat`: the softest of them are so flat that following them would lead away. It gives up, and returns the best
    point it saw, when the mode is lost or a step has to be taken back twice in a row; a new exact Hessian is then the
    way on. Returns (x, steps).
    """
    from atomistic_foundation.saddle.refine import _bofill_update, _projected_modes

    x, g, H = np.asarray(x, float).copy(), np.asarray(pes.gradient(x)), np.asarray(pes.hessian(x))
    follow, best, back = None, (largest_force(g), x), 0
    for step in range(most + 1):
        lam, V, Q = _projected_modes(H, x)
        U = Q @ V
        same = np.ones(1) if follow is None else np.abs(U[:, :3].T @ follow)
        t = int(np.argmax(same))
        if same[t] < 0.5:
            note("  往頂點走：跟丟了原本的方向")
            break
        q = U.T @ g
        ridge = lam[t] < -1e-3                  # while it still curves upward, go up a full step
        top = -q[t] / lam[t] if ridge else np.copysign(trust, q[t])
        if ridge and largest_force(g) < flat and abs(top) < near:
            return x, step
        if step == most:
            break
        dq = -q / np.maximum(np.abs(lam), damp) if largest_force(g) >= flat else np.zeros_like(q)
        dq[t] = 0.0
        dq *= min(1.0, trust / max(np.linalg.norm(dq), 1e-12))
        dq[t] = np.clip(top, -trust, trust)
        s = U @ dq
        g1 = np.asarray(pes.gradient(x + s))
        H = _bofill_update(H, s, g1 - g)
        note(f"  往頂點走，第 {step + 1} 步：fmax {largest_force(g1):.5f}，沿虛頻 {dq[t]:+.3f} Å")
        if largest_force(g1) > 2 * max(largest_force(g), flat):     # take it back; the Hessian has learned from it
            trust, back = trust / 2, back + 1
            if back == 2:
                break
            continue
        follow, x, g, back = U[:, t], x + s, g1, 0
        if largest_force(g) < best[0]:
            best = (largest_force(g), x)
    return best[1], step


def frequencies(H, x, symbols):
    """All vibrations in cm^-1, imaginary ones as negative numbers. Mass-weighted, without translation and rotation."""
    from ase.data import atomic_masses, atomic_numbers

    from tsfind.geometry import EV

    mass = np.array([atomic_masses[atomic_numbers[s]] for s in symbols])
    p, m = np.asarray(x, float).reshape(-1, 3), np.repeat(mass, 3) ** 0.5
    p = p - mass @ p / mass.sum()
    whole = np.array([np.tile(e, len(p)) for e in np.eye(3)] + [np.cross(e, p).reshape(-1) for e in np.eye(3)])
    rest = np.linalg.svd((whole * m).T)[0][:, 6:]
    w = np.linalg.eigvalsh(rest.T @ (H * EV / np.outer(m, m)) @ rest)
    return np.sign(w) * CM * np.sqrt(np.abs(w))


def look(pes, job, x, note):
    """The Hessian at x: how many imaginary modes, how far from the top, and the way down on either side."""
    from atomistic_foundation.saddle.refine import _projected_modes
    from tsfind import certify as C

    symbols, H = job["rx"].symbols, pes.hessian(x)
    cert, g = C.classify(pes, x, job["rx"], log=note), pes.gradient(x)      # the program's count, on this Hessian
    lam, V, Q = _projected_modes(H, x)
    v = Q @ V[:, 0]                             # the direction tsfind.certify.irc displaces along
    v /= np.linalg.norm(v)
    slope = float(g @ v)
    cm = frequencies(H, x, symbols)
    q = dict(E_Ha=cert.energy, **above(job, cert.energy), fmax=largest_force(g),
             n_negative=int(cert.n_negative), lowest_cm=cm[:8].tolist(), lowest_Ha_A2=lam[:8].tolist(),
             distance_from_top_A=-slope / float(lam[0]), bonds=dict(zip(job["labels"], lengths(job, x))), x=x.tolist())
    note(f"  虛頻 {q['n_negative']} 個，最低的 4 個頻率 {np.array2string(cm[:4], precision=0)} cm-1；fmax {q['fmax']:.5f}；"
         f"離頂點 {abs(q['distance_from_top_A']):.3f} Å；" + (
             f"能障 {q['barrier_vs_complex_eV']:+.3f} eV（從靠在一起的反應物算）、{q['barrier_vs_apart_eV']:+.3f} eV（從分開的算）"
             if job["zero"] else "兩端還沒算完，先不換算能障"))
    return q, v


class Held:
    """The surface with a spring on each of the four changing bonds, at the length it has now."""

    def __init__(self, pes, job, x):
        self.pes, self.pairs, self.rest = pes, job["rx"].changing, lengths(job, x)

    def _get(self, x):
        e, g = self.pes._get(x)
        p, g = np.asarray(x, float).reshape(-1, 3), g.reshape(-1, 3).copy()
        for (a, b), d in zip(self.pairs, self.rest):
            v = p[a - 1] - p[b - 1]
            r = np.linalg.norm(v)
            e += SPRING / 2 * (r - d) ** 2
            g[a - 1] += SPRING * (r - d) * v / r
            g[b - 1] -= SPRING * (r - d) * v / r
        return e, g.reshape(-1)

    def stiffen(self, H, x):
        """The Hessian at the held structure, with what the springs add."""
        H, p = np.array(H, float), np.asarray(x, float).reshape(-1, 3)
        for a, b in self.pairs:
            u = np.zeros(p.size)
            u[3 * a - 3:3 * a] = (p[a - 1] - p[b - 1]) / np.linalg.norm(p[a - 1] - p[b - 1])
            u[3 * b - 3:3 * b] = -u[3 * a - 3:3 * a]
            H += SPRING * np.outer(u, u)
        return H


def push(pes, job, x, note):
    """Away from the imaginary modes that have nothing to do with the reaction, and down, with the four bonds held."""
    from atomistic_foundation.saddle.refine import _projected_modes

    held = Held(pes, job, x)
    H = held.stiffen(pes.hessian(x), x)
    lam, V, Q = _projected_modes(H, x)
    for t in np.flatnonzero(lam < -1e-3):
        v = Q @ V[:, t]
        v *= PUSH / largest_force(v)
        x = min((x + v, x - v), key=lambda y: held._get(y)[0])
    x, steps, settled = settle(held, x, H, note, flat=0.002, left=0.001, most=40)
    note(f"  推開並放鬆 {steps} 步{'' if settled else '，還沒停'}")
    return x


# --- the two sides -----------------------------------------------------------------------------

class Recorded:
    """The surface, writing one line and one frame per structure the minimiser asks about."""

    def __init__(self, pes, job, side, folder, note, silent, to_an_end):
        self.pes, self.job, self.side, self.note = pes, job, side, note
        self.silent, self.to_an_end = silent, to_an_end
        self.rows, self.last = [], None
        self.table = open(folder / f"steps_{side}.csv", "w", newline="", encoding="utf-8")
        self.path = open(folder / f"path_{side}.xyz", "w", encoding="utf-8")
        self.write = csv.writer(self.table)
        self.write.writerow(["step", "E_Ha", "eV_vs_TS", "fmax_Ha_per_A", *job["labels"]])

    def energy(self, x):
        return self.pes.energy(x)

    def gradient(self, x):
        e, g = self.pes._get(x)
        if self.last is None or not np.array_equal(x, self.last):
            self.last = np.array(x, float)
            self._record(e, g)
        return g.copy()

    def _record(self, e, g):
        from tsfind.geometry import EV

        job, step = self.job, len(self.rows)
        row = dict(step=step, E_Ha=e, eV_vs_TS=(e - job["E_ts"]) * EV, **above(job, e),
                   fmax=largest_force(g), bonds=dict(zip(job["labels"], lengths(job, self.last))))
        self.rows.append(row)
        self.write.writerow([step, f"{e:.8f}", f"{row['eV_vs_TS']:.4f}", f"{row['fmax']:.6f}",
                             *[f"{d:.4f}" for d in row["bonds"].values()]])
        text = (f"{self.side} {step:3d}  {row['eV_vs_TS']:+.4f} eV  fmax {row['fmax']:.5f}  "
                + "  ".join(f"{n} {d:.3f}" for n, d in row["bonds"].items()))
        self.path.write(f"{len(job['rx'].symbols)}\n{text}\n" + "".join(
            f"{s:2s} {a[0]:14.8f} {a[1]:14.8f} {a[2]:14.8f}\n"
            for s, a in zip(job["rx"].symbols, self.last.reshape(-1, 3))))
        self.table.flush()
        self.path.flush()
        if step >= self.silent:
            self.note("  " + text)
        if self.to_an_end and row["fmax"] < SIDE_TIGHT and row["eV_vs_TS"] < 0 and side_of(job, self.last):
            raise Arrived

    def close(self):
        self.table.close()
        self.path.close()


def relax(pes, job, side, start, folder, note):
    """Follow one side down. Every pass reads the one before it back from the store and goes on from there."""
    from atomistic_foundation.saddle.minimize import fire_minimize
    from tsfind.ensemble import _side_class

    seen, stops = 0, []
    for limit in (SIDE_FMAX, SIDE_TIGHT, SIDE_REST):
        surface = Recorded(pes, job, side, folder, note, silent=seen, to_an_end=limit == SIDE_REST)
        try:
            r = fire_minimize(surface, start, fmax_tol=limit, max_iter=SIDE_STEPS)
            x, stopped = r.x, bool(r.converged)
        except Arrived:
            x, stopped = surface.last, True
        surface.close()
        seen, end, where = len(surface.rows), surface.rows[-1], side_of(job, x)
        made, intact = _side_class(job["rx"], x)
        stops.append(dict(limit=limit, stopped=stopped, side_of=where, tsfind_made=bool(made),
                          tsfind_intact=bool(intact), **end))
        note(f"  {side}：{'停在' if stopped else '還沒停，已經走了'}第 {end['step']} 步（標準 {limit}），"
             f"比過渡態{'低' if end['eV_vs_TS'] < 0 else '高'} {abs(end['eV_vs_TS']):.3f} eV，"
             f"{SIDES[where]}")
        if (end["eV_vs_TS"] < 0 and where in ("reactant", "product")) or not stopped:
            break
        if end["eV_vs_TS"] < 0 and where and limit == SIDE_TIGHT:
            break
    return dict(stopped=stopped, side_of=where, stops=stops, last=end, x=x.tolist())


def judge(sides):
    """('pass' | 'fail' | None, reason). None means that the calculation did not settle it."""
    for side, s in sides.items():
        if s["last"]["eV_vs_TS"] >= 0:
            return None, f"{side} 停下來的地方比過渡態還高"
        if not s["stopped"]:
            return None, f"{side} 走了 {SIDE_STEPS} 步還沒停"
        if s["side_of"] is None:
            return None, f"{side} 停在反應物側和產物側以外的地方"
    products = sum(s["side_of"].startswith("product") for s in sides.values())
    if products == 1:
        return "pass", "剛好 1 個虛頻，一側是反應物側，一側是產物側"
    return "fail", f"剛好 1 個虛頻，但兩側都是{'產物側' if products else '反應物側'}"


# --- the two ends --------------------------------------------------------------------------------

def settle(pes, x, H, note, trust=0.10, flat=SETTLED, left=TO_GAIN, most=SETTLE_STEPS):
    """Relax x into the minimum beside it: BFGS that starts from the model's Hessian, with a limit on each step.

    A small force is not enough where the molecule is soft, so it also asks how much the quadratic model could still
    gain. Steps stay short: turning a whole molecule in a straight line stretches its bonds. Returns (x, steps, whether
    it settled).
    """
    from atomistic_foundation.saddle.refine import _projected_modes
    from tsfind.geometry import EV

    x = np.asarray(x, float).reshape(-1).copy()
    e, g = pes._get(x)
    for step in range(most + 1):
        lam, V, Q = _projected_modes(H, x)
        U, k = Q @ V, np.maximum(np.abs(lam), 0.003)
        q = U.T @ g
        gain = float((q ** 2 / k).sum()) / 2 * EV
        if largest_force(g) < flat and gain < left:
            return x, step, True
        if step == most:
            break
        s = U @ (-q / k)
        s *= min(1.0, trust / largest_force(s))
        e1, g1 = pes._get(x + s)
        note(f"    第 {step + 1} 步：{(e1 - e) * EV:+.4f} eV，fmax {largest_force(g1):.5f}")
        if e1 > e + 4e-6:                       # too far; what it saw there says little about this place
            trust = min(trust, largest_force(s)) / 2
            continue
        B = (U * k) @ U.T                       # the curvature the step used; positive, so BFGS keeps it positive
        Bs, y = B @ s, g1 - g
        if y @ s < 0.2 * (s @ Bs):              # Powell's damping, where the surface curves the other way
            t = 0.8 * (s @ Bs) / (s @ Bs - y @ s)
            y = t * y + (1 - t) * Bs
        H = B + np.outer(y, y) / (y @ s) - np.outer(Bs, Bs) / (s @ Bs)
        x, e, g, trust = x + s, e1, g1, min(1.5 * trust, 0.15)
    return x, step, False


def run_ends(job, report):
    """Both ends whole and every molecule alone. Nothing here can fail; what looks odd is said and left to us."""
    from tsfind.geometry import EV

    rx, note, names, odd = job["rx"], report.note, dict(reactant="反應物", product="產物"), []
    done = {}
    for label, part in sorted(job["parts"].items(), key=lambda item: len(item[1]["atoms"])):
        end, _, alone = label.partition("_")
        what = f"{names[end]}{f'的第 {alone} 個分子' if alone else '（整個）'}"
        note(f"  {what}，{len(part['atoms'])} 個原子")
        pes = report.surface([rx.symbols[i - 1] for i in part["atoms"]])
        x, steps, settled = settle(pes, part["x"], part["H"].astype(float), note)
        done[label] = dict(E_Ha=pes.energy(x), fmax=largest_force(pes.gradient(x)), steps=steps, settled=settled,
                           atoms=[int(i) for i in part["atoms"]], x=x.tolist())
        if not settled:
            odd.append(f"{what}走了 {steps} 步還沒停")
        report.keep(structures=done)
    whole = {end: done[end]["E_Ha"] for end in names}
    apart = {end: sum(d["E_Ha"] for label, d in done.items() if label.startswith(f"{end}_")) or whole[end]
             for end in names}
    binding = {end: (whole[end] - apart[end]) * EV for end in names if apart[end] != whole[end]}
    energy, published = (apart["product"] - apart["reactant"]) * EV, rx.metadata["published"]["reaction_eV"]
    for end in names:
        here = side_of(job, done[end]["x"])
        if here != end:
            odd.append(f"{names[end]}（整個）放鬆後{SIDES[here]}")
        if end in binding and not BINDING[0] < binding[end] < BINDING[1]:
            odd.append(f"{names[end]}靠在一起的能量是 {binding[end]:+.2f} eV，超出 {BINDING}")
    note(f"  反應能量 {energy:+.2f} eV（公開資料用另一種 DFT 算的是 {published:+.2f}）；靠在一起多穩定："
         + "、".join(f"{names[end]} {b:+.3f} eV" for end, b in binding.items()))
    if abs(energy - published) > ODD_ENERGY:
        odd.append(f"反應能量和公開資料差 {abs(energy - published):.2f} eV，請先停下來告訴我們")
    known = rx.metadata.get("known")            # one reaction of the kit comes with the answer, to check the machine
    if known:
        off = max([abs(energy - known["reaction_eV"]), *(abs(b - known["binding_eV"][e]) for e, b in binding.items())])
        note(f"  和我們在 CPU 上用同一套 DFT 算的（反應能量 {known['reaction_eV']:+.3f} eV）"
             f"{'相符' if off <= SAME_ENERGY else '不符'}，最多差 {off:.4f} eV")
        if off > SAME_ENERGY:
            odd.append("和我們用同一套 DFT 算的不符，請先停下來告訴我們")
    report.keep(energies=dict(complex=whole["reactant"], apart=apart["reactant"]), reaction_eV=energy,
                binding_eV=binding)
    return report.finish(None if odd else "pass", "；".join(odd) or f"兩端都放鬆好了，反應能量 {energy:+.2f} eV")


# --- one candidate from start to finish ----------------------------------------------------------

def climb(pes, job, x, report, pushed=False):
    """Refine as tsfind does, then walk to the top if that stopped beside it. Returns (x, look, way down, on the top).

    After a push it does not walk up again from a place without any imaginary mode: that is a valley.
    """
    from atomistic_foundation.saddle.refine import refine_saddle

    note = report.note
    ref = refine_saddle(pes, x, fmax_tol=FMAX, max_steps=REFINE_STEPS, hessian_recompute=5, use_analytic=True)
    x, steps, how = ref.x, int(ref.steps), "精修"
    for left in range(ROUNDS, -1, -1):
        note(f"  {how} {steps} 步")
        q, v = look(pes, job, x, note)
        report.result["rounds"].append(dict(how=how, steps=steps, **q))
        report.keep()
        on_top = q["fmax"] < FMAX and q["lowest_Ha_A2"][0] < 0 and abs(q["distance_from_top_A"]) <= OFFSET
        if on_top or not left or pushed and not q["n_negative"]:
            return x, q, v, on_top
        (x, steps), how = walk(pes, x, note, trust=0.30 if left == ROUNDS else 0.15), "往頂點走"


def run_candidate(job, report):
    from atomistic_foundation.saddle.verify import try_analytic_hessian

    note = report.note
    report.keep(odd_bonds_at_start=job["odd"], rounds=[])
    pes, x = report.surface(job["rx"].symbols), job["x"]
    note(f"  起點 fmax {largest_force(pes.gradient(x)):.5f}")
    H, source = try_analytic_hessian(pes, x)    # the refinement starts from this one; better to know now
    if H is None:
        return report.finish(None, f"這個環境算不出解析的曲率：{source}")
    if (where := side_of(job, x)) in ("reactant", "product"):       # the model slid off the ridge all the way to an end
        q, _ = look(pes, job, x, note)
        report.keep(ts=q, starts_at=where)
        return report.finish("fail", f"起點的四根鍵已經和{'產物' if where == 'product' else '反應物'}一樣，不是過渡態"
                                     f"（虛頻 {q['n_negative']} 個）")
    x, q, v, on_top = climb(pes, job, x, report)
    report.keep(ts=q)
    found, useless = lengths(job, x), ""
    for turn in range(1, PUSHES + 1):
        if not on_top or not 1 < q["n_negative"] <= MOST_MODES:
            break
        note(f"  虛頻有 {q['n_negative']} 個，把和反應無關的方向推開再試，第 {turn} 輪")
        if turn == 1:
            report.keep(before_push=q)
        x1, q1, v1, on_top1 = climb(pes, job, push(pes, job, x, note), report, pushed=True)
        gone = max(abs(a - b) for a, b in zip(lengths(job, x1), found))
        if gone > FAR or not on_top1 or q1["n_negative"] >= q["n_negative"]:
            useless = (f"推開以後有一根鍵變了 {gone:.2f} Å，已經離開原來的過渡態" if gone > FAR else
                       "推開以後一個都不剩，這裡是谷底" if not q1["n_negative"] else "推開沒有用")
            note(f"  {useless}，維持推開前的結果")
            break
        x, q, v = x1, q1, v1
        report.keep(ts=q)
    if not on_top:
        return report.finish(None, f"走了 {ROUNDS} 輪還沒到頂點：fmax {q['fmax']:.4f}，"
                                   f"離頂點 {abs(q['distance_from_top_A']):.2f} Å")
    if q["n_negative"] != 1:
        return report.finish("fail", f"虛頻有 {q['n_negative']} 個，不是 1 個{f'；{useless}' if useless else ''}")

    job["E_ts"] = q["E_Ha"]
    scale, sides = SIDE_STEP / largest_force(v), {}
    for sign, side in ((+1.0, "fwd"), (-1.0, "rev")):
        sides[side] = relax(pes, job, side, x + sign * scale * v, report.folder, note)
        first = [s["stops"][0] for s in sides.values()]
        report.keep(sides=sides, tsfind_would_say_connects=any(s["tsfind_made"] for s in first) and any(
            s["tsfind_intact"] for s in first))
    verdict, why = judge(sides)
    if "before_push" in report.result:
        why += f"（推開前有 {report.result['before_push']['n_negative']} 個虛頻）"
    return report.finish(verdict, why)


# --- the items one after the other ---------------------------------------------------------------

def versions():
    from importlib.metadata import PackageNotFoundError, version

    found = {}
    for package in ("pyscf", "gpu4pyscf-cuda12x", "gpu4pyscf-cuda11x", "cupy-cuda12x", "numpy", "scipy"):
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            pass
    try:
        import cupy

        found["gpu"] = cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()
    except Exception:
        found["gpu"] = "unknown"
    return found


class Report:
    """The folder of one item: log.txt gets every line that is printed, result.json is rewritten after every step."""

    def __init__(self, job, folder):
        from tsfind.surfaces import REFERENCE_LEVEL

        folder.mkdir(parents=True, exist_ok=True)
        self.folder, self.level, self.began = folder, REFERENCE_LEVEL, time.time()
        self.count = dict(gradients=0, hessians=0, reused=0, gradient_s=0.0, hessian_s=0.0)
        self.words = {"pass": "完成", None: "要再看一下"} if job["name"].endswith("_ends") else {
            "pass": "通過", "fail": "不通過", None: "沒有結論"}
        self.result = dict(item=job["name"], reaction=job["rx"].name, dft=self.level, versions=versions(),
                           finished=False, verdict=None, why="")
        self.note(f"{job['name']}（{len(job['rx'].symbols)} 個原子），{self.result['versions']}")
        self.keep()

    def surface(self, symbols):
        return Stored(symbols, self.level, self.folder / "store", self.note, self.count)

    def note(self, text):
        line = f"{time.strftime('%m-%d %H:%M:%S')}  {text}"
        print(line, flush=True)
        with open(self.folder / "log.txt", "a", encoding="utf-8") as log:
            print(line, file=log)

    def keep(self, **new):
        self.result.update(new, hours_this_start=round((time.time() - self.began) / 3600, 2),
                           cost_this_start=self.count)
        part = self.folder / "result.json.part"
        part.write_text(json.dumps(self.result, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(part, self.folder / "result.json")

    def finish(self, verdict, why):
        self.keep(finished=True, verdict=verdict, why=why)
        self.note(f"=== {self.result['item']} {self.words[verdict]}：{why} ===")
        return verdict


def read(out, item):
    f = out / item / "result.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def attempt(job, out):
    """One item. An error in it does not stop the ones after it, and what was computed stays stored."""
    report = Report(job, out / job["name"])
    ends = read(out, f"{job['rx'].name}_ends")
    job["zero"] = ends["energies"] if ends.get("finished") else {}
    try:
        return (run_ends if job["name"].endswith("_ends") else run_candidate)(job, report)
    except Exception as exc:
        traceback.print_exc()                   # on the screen only: it shows the paths of this machine
        # One line, and without the paths of this machine: check_results.py shows it, and that screen is passed on.
        error = re.sub(r"[^\s'\"]*[/\\][^\s'\"]*", "…", " ".join(f"{type(exc).__name__}: {exc}".split()))[:300]
        report.keep(error=error)
        report.note(f"=== {job['name']} 中途出錯，先跳過：{error} ===")
        return None


def state(result):
    """One line on how far an item has come."""
    if not result:
        return "還沒開始"
    if not result["finished"]:
        stuck = f"中途出錯（{result['error']}）" if "error" in result else "算到一半"
        return stuck + "，再執行一次就會接著算"
    if result["item"].endswith("_ends"):
        return ("完成：" if result["verdict"] else "要再看一下：") + result["why"]
    return {"pass": "通過：", "fail": "不通過：", None: "沒有結論："}[result["verdict"]] + result["why"]


def main() -> int:
    ap = argparse.ArgumentParser(description="用 DFT 算新反應的兩端和過渡態候選，說明在檔案開頭")
    ap.add_argument("names", nargs="*", metavar="反應或項目", help="例如 qm10 或 qm10_s0；可以一次給好幾個")
    ap.add_argument("--check", action="store_true", help="只核對檔案，不做 DFT")
    ap.add_argument("--list", action="store_true", help="每一項算到哪裡")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="結果放哪裡，預設是這個檔案旁邊的 out/")
    a = ap.parse_args()
    kit = items()
    everything = [item for group in kit.values() for item in group]
    unknown = sorted(set(a.names) - set(kit) - set(everything))
    if unknown:
        ap.error(f"沒有這個反應或項目：{'、'.join(unknown)}。反應有：{'、'.join(kit)}")
    if a.list:
        for item in everything:
            print(f"{item:10s} {state(read(a.out, item))}")
        return 0
    if not a.check and not a.names:
        ap.error("請給反應的名字，或用 --check、--list")
    wanted = list(dict.fromkeys(item for name in a.names for item in kit.get(name, [name]))) or everything
    jobs = [load(item) for item in wanted]
    if a.check:
        for job in jobs:
            print(f"{job['name']:10s} " + (
                f"{len(job['parts'])} 個結構" if "x" not in job else "  ".join(
                    f"{n} {d:.2f}" for n, d in zip(job["labels"], lengths(job, job["x"])))
                + (f"  （不該變的 {'、'.join(job['odd'])} 也變了，這是已知的）" if job["odd"] else "")))
        print(f"{len({job['rx'].name for job in jobs})} 個反應、{sum('x' in job for job in jobs)} 個候選都核對過了")
        return 0
    settled = [attempt(job, a.out) for job in jobs]
    return 0 if all(settled) else 3


if __name__ == "__main__":
    sys.exit(main())
