"""核對 certify_batch.py 算完的結果。只讀 out/，不做 DFT，不用顯示卡，也不影響正在跑的工作，幾秒鐘就好。

用跑 certify_batch.py 的同一個 Python 執行，KIT 是這個檔案所在的資料夾：

    python KIT/check_results.py                   逐項核對，再列出每個反應和每個候選的結果，一到兩個畫面
    python KIT/check_results.py qm10              只看這個反應的細節，也可以只給一個候選，例如 qm10_s0
    python KIT/check_results.py --out 路徑/out     out/ 不在這個檔案旁邊的時候

除了 numpy，不需要別的套件，也沒有用到 certify_batch.py 的程式：能量和受力從存檔重新讀，虛頻用存下來的曲率重新數，
兩側用停下來那個結構的鍵長重新判斷。兩邊算出來一樣，才會印「相符」。畫面上不會出現電腦名稱、帳號或路徑。
"""
import argparse
import hashlib
import json
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LEVEL = dict(functional="wb97x", basis="6-311+g(d,p)", disp="d3bj", df=True)
PACKAGES = {"pyscf": "2.13.1", "gpu4pyscf-cuda12x": "1.7.4", "cupy-cuda12x": "14.1.1"}     # uv.lock of tsfinder
SAME_EV = 0.01                                  # further from our numbers for qm10, something is different
FMAX, OFFSET, NEGATIVE = 0.005, 0.10, 1e-3      # Ha/A; A from the top; Ha/A^2, where an imaginary mode starts to count
RADIUS = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "Si": 1.11, "Cl": 1.02}       # covalent, A
MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "Si": 28.085, "Cl": 35.45}
EV, CM = 27.211386245988, 521.47                # Ha -> eV; sqrt(eV / A^2 / amu) -> cm^-1
WORD = {"pass": "通過", "fail": "不通過", None: "沒結論"}
BOTH = ["反應物側", "產物側"]


# --- reading what is on the disk ----------------------------------------------------------------

def read_xyz(path):
    lines = path.read_text(encoding="utf-8").split("\n")
    rows = [line.split() for line in lines[2:2 + int(lines[0])]]
    return [r[0] for r in rows], np.array([[float(v) for v in r[1:4]] for r in rows]).ravel()


class Item:
    """One candidate, or the two ends of a reaction."""

    def __init__(self, name, out, symbols=None):
        self.name, self.reaction, self.folder = name, name.split("_")[0], out / name
        self.symbols, self.start = (symbols, None) if symbols else read_xyz(HERE / "candidates" / f"{name}.xyz")
        f = self.folder / "result.json"
        r = self.result = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        self.done, self.verdict = bool(r.get("finished")), r.get("verdict")
        self.ts, self.sides = r.get("ts"), r.get("sides", {})
        self.state = WORD[self.verdict] if self.done else "出錯" if "error" in r else "算一半" if r else "未開始"

    def stored(self, kind, x, atoms=None):
        """What certify_batch.py kept for exactly this structure, or None. The name is a hash of level, atoms and x."""
        symbols = [self.symbols[i - 1] for i in atoms] if atoms is not None else self.symbols
        salt = (json.dumps(LEVEL, sort_keys=True) + " ".join(symbols)).encode()
        same = (np.round(np.asarray(x, float), 9) + 0.0).tobytes()
        f = self.folder / "store" / f"{kind}_{hashlib.sha1(salt + same).hexdigest()[:20]}.npz"
        return np.load(f) if f.exists() else None


# --- the same quantities, worked out again ------------------------------------------------------

def modes(symbols, x, H):
    """(curvatures in Ha/A^2, frequencies in cm^-1, share of every atom in each mode), lowest first.

    The motion of the molecule as a whole is taken out: of the plain Hessian for the curvatures, which decide what
    counts as imaginary, and of the mass-weighted one for the frequencies, as PySCF's harmonic_analysis does.
    certify_batch.py, like the project's records, takes the plain motion out of both, so its strong frequencies are a
    few percent smaller; the count is the same. The details of a candidate show both numbers.
    """
    m, p, H = np.array([MASS[s] for s in symbols]), np.asarray(x, float).reshape(-1, 3), (H + H.T) / 2

    def inner(weight, centre):                  # an orthonormal basis of everything but shifts and turns
        shifts = [np.tile(e, (len(p), 1)) for e in np.eye(3)]
        turns = [np.cross(e, p - centre) for e in np.eye(3)]
        whole = np.array([(weight[:, None] * v).ravel() for v in shifts + turns]).T
        return np.linalg.svd(whole, full_matrices=True)[0][:, 6:]

    Q = inner(np.ones(len(p)), p.mean(0))
    curvature = np.linalg.eigvalsh(Q.T @ H @ Q)
    w = np.repeat(m, 3) ** -0.5
    Q = inner(np.sqrt(m), m @ p / m.sum())
    lam, V = np.linalg.eigh(Q.T @ (H * EV * np.outer(w, w)) @ Q)
    share = ((Q @ V).reshape(len(p), 3, -1) ** 2).sum(1)
    return curvature, np.sign(lam) * CM * np.sqrt(np.abs(lam)), share


def side(bonds):
    """'反應物側', '產物側' or '都不是', from the four bonds alone: the first two break, the last two form."""
    stretch = [d / sum(RADIUS[atom.rstrip("0123456789")] for atom in name.split("-")) for name, d in bonds.items()]
    old, new = stretch[:2], stretch[2:]
    if max(old) < 1.25 and max(new) > 1.30:
        return "反應物側"
    if max(new) < 1.25 and max(old) > 1.30:
        return "產物側"
    return "都不是"


def again(c):
    """What result.json says about a finished candidate, recomputed from the store. None if the files are not there."""
    top, curved = c.stored("gradient", c.ts["x"]), c.stored("hessian", c.ts["x"])
    ends = {name: c.stored("gradient", s["x"]) for name, s in c.sides.items()}
    if top is None or curved is None or None in ends.values():
        return None
    E, g, H = float(top["e"]), top["g"], curved["H"]
    curvature, cm, share = modes(c.symbols, c.ts["x"], H)
    lam, V = np.linalg.eigh((H + H.T) / 2)
    a = dict(E=E, n=int((curvature < -NEGATIVE).sum()), cm=cm, share=share)
    a["on_top"] = bool(np.linalg.norm(g.reshape(-1, 3), axis=1).max() < FMAX and abs(g @ V[:, 0] / lam[0]) <= OFFSET)
    a["pass"] = (a["n"] == 1 and sorted(side(s["last"]["bonds"]) for s in c.sides.values()) == BOTH
                 and all(float(end["e"]) < E for end in ends.values()))
    return a


def ends_again(c):
    """(reaction energy, how much the reactants gain from being close) in eV from the store, or None."""
    E = {}
    for label, s in c.result["structures"].items():
        kept = c.stored("gradient", s["x"], s["atoms"])
        if kept is None:
            return None
        E[label] = float(kept["e"])
    apart = {end: sum(e for label, e in E.items() if label.startswith(f"{end}_")) or E[end]
             for end in ("reactant", "product")}
    return (apart["product"] - apart["reactant"]) * EV, (E["reactant"] - apart["reactant"]) * EV


# --- printing -----------------------------------------------------------------------------------

def row(*cells):
    """(text, width) pairs, a Chinese character being two wide; a negative width aligns to the right."""
    out = []
    for text, width in cells:
        gap = " " * (abs(width) - sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text))
        out.append(text + gap if width > 0 else gap + text)
    print("  ".join(out).rstrip())


def item(title, checked, good, bad="不符"):
    """One line of the list. `checked` maps an item to True, False or None (nothing stored to compare with).

    `good` is what the line says if all agree; the names of those that do not are put in front of a `good` that ends
    in a bracket, because that one holds the numbers."""
    wrong = [n for n, ok in checked.items() if ok is False]
    lost = [n for n, ok in checked.items() if ok is None]
    named = "、".join(wrong[:6]) + (f" 等 {len(wrong)} 個" if len(wrong) > 6 else "")
    word, text = (bad, f"{named}：{good}" if good.endswith("）") else named) if wrong else ("相符", good)
    if len(lost) == len(checked):
        word, text = "還不能查", "找不到存檔（out/<項目>/store）" if checked else "要查的還沒算完"
    elif lost:
        word, text = word if wrong else "沒查完", text + f"（{'、'.join(lost)} 找不到存檔）"
    row((title, 12), (word, 8), (text, 1))
    return not wrong and not lost


def begun(c):
    """Did it start from the structures of this kit?"""
    if c.start is not None:
        return c.stored("gradient", c.start) is not None
    kit = np.load(HERE / "ends" / f"{c.reaction}.npz")
    parts = [key[:-2] for key in kit.files if key.endswith("_x")]
    return all(c.stored("gradient", kit[f"{part}_x"], kit[f"{part}_atoms"]) is not None for part in parts)


def checks(ends, done, r):
    """The list, one line each. True if everything that should agree does."""
    def each(test, among):
        return {c.name: bool(test(c, r[c.name])) if r[c.name] else None for c in among}

    def barrier(c, a):
        zero = ready[c.reaction].result["energies"] if c.reaction in ready else {}
        return all(abs((a["E"] - e) * EV - c.ts[f"barrier_vs_{which}_eV"]) < 5e-4 for which, e in zero.items()
                   if c.ts[f"barrier_vs_{which}_eV"] is not None)

    ready = {c.reaction: c for c in ends if c.done}
    known = json.loads((HERE / "reactions.json").read_text(encoding="utf-8"))["reactions"]
    energies, off, said = {}, {}, []
    for name, c in ready.items():
        new = ends_again(c)
        energies[c.name] = new and bool(abs(new[0] - c.result["reaction_eV"]) < 5e-4
                                        and abs(new[1] - c.result["binding_eV"].get("reactant", 0.0)) < 5e-4)
        if "known" in known[name]:
            ours = (known[name]["known"]["reaction_eV"], known[name]["known"]["binding_eV"]["reactant"])
            theirs = (c.result["reaction_eV"], c.result["binding_eV"]["reactant"])
            off[c.name] = all(abs(a - b) <= SAME_EV for a, b in zip(ours, theirs))
            said.append("{} 的反應能量 {:.3f}（我們 {:.3f}）、靠在一起 {:.3f}（我們 {:.3f}）".format(
                name, theirs[0], ours[0], theirs[1], ours[1]))
    everything = [*ready.values(), *done]
    settled = [c for c in done if c.verdict]
    fine = [
        item("DFT 設定", {c.name: c.result["dft"] == LEVEL for c in everything}, "都是 wB97X + D3(BJ) / 6-311+G(d,p)"),
        item("起點結構", {c.name: begun(c) for c in everything}, "都從任務包附的結構開始算"),
        item("兩端的能量", energies, "用存檔重算，反應能量和紀錄一樣"),
        item("能量和能障", each(lambda c, a: abs(a["E"] - c.ts["E_Ha"]) < 1e-7 and barrier(c, a), done), "用存檔重算，和紀錄一樣"),
        item("虛頻個數", each(lambda c, a: a["n"] == c.ts["n_negative"]
                          and abs(a["cm"][0] - c.ts["lowest_cm"][0]) < 5 + 0.05 * abs(a["cm"][0]), done),
             "用存下來的曲率重新數，和紀錄一樣"),
        item("停在頂點上", each(lambda c, a: a["on_top"], [c for c in settled if "starts_at" not in c.result]),
             f"受力小於 {FMAX} Ha/Å，離頂點 {OFFSET:.2f} Å 以內"),
        item("通過或不通過", each(lambda c, a: a["pass"] == (c.verdict == "pass"), settled),
             "用虛頻和兩側的鍵長重新判斷，和紀錄一樣"),
        item("已知的答案", off, "；".join(said))]
    locked = tuple(PACKAGES.values())
    used = {c.name: tuple(c.result["versions"].get(p, "沒有") for p in PACKAGES) for c in everything}
    item("套件版本", {name: v == locked for name, v in used.items()},
         "pyscf {}、gpu4pyscf {}、cupy {}".format(*locked), bad="不同")
    for v in sorted(set(used.values()) - {locked}):
        print("              用的是 pyscf {}、gpu4pyscf {}、cupy {}。不一定有問題，請一起告訴我們".format(*v))
    return all(fine)


def reactions(ends, some):
    """One line per reaction. The published numbers come from another DFT and are only there to compare with."""
    known = json.loads((HERE / "reactions.json").read_text(encoding="utf-8"))["reactions"]
    form = (6, 10, -10, -8, -10, -12, -14, -8, -8)
    row(*zip(("反應", "兩端", "反應能量", "（公開）", "靠在一起", "通過／算完", "能障最低", "（公開）", "受力／曲率"), form))
    for c in ends:
        mine, public = [i for i in some if i.reaction == c.reaction], known[c.reaction]["published"]
        good = [i for i in mine if i.verdict == "pass" and i.ts["barrier_vs_apart_eV"] is not None]
        best = min(good, key=lambda i: i.ts["E_Ha"], default=None)
        costs = [i.result.get("cost_this_start", {}) for i in mine]
        n, s, m, t = (sum(cost.get(what, 0) for cost in costs)
                      for what in ("gradients", "gradient_s", "hessians", "hessian_s"))
        row(*zip((c.reaction, ("完成" if c.verdict else "要再看") if c.done else c.state,
                  f"{c.result['reaction_eV']:.3f}" if c.done else "", f"{public['reaction_eV']:.2f}",
                  f"{c.result['binding_eV'].get('reactant', 0.0):.3f}" if c.done else "",
                  f"{sum(i.verdict == 'pass' for i in mine)}／{sum(i.done for i in mine)}",
                  f"{best.name.split('_')[1]} {best.ts['barrier_vs_apart_eV']:.3f}" if best else "",
                  f"{public['barrier_eV']:.2f}", f"{s / n:.0f}／{t / m:.0f} 秒" if n and m else ""), form))


def candidates(some, columns=3):
    """The candidates, three to a line, read downwards."""
    form, deep = (8, 6, -6, -4, -5), -(-len(some) // columns)
    row(*[cell for _ in range(columns) for cell in zip(("候選", "判定", "能障", "虛頻", "最低"), form)])
    for i in range(deep):
        cells = []
        for c in some[i::deep]:
            q, before = c.ts or {}, c.result.get("before_push")
            up = q.get("barrier_vs_apart_eV")
            count = (f"{before['n_negative']}>" if before else "") + str(q["n_negative"]) if q else ""
            cells += zip((c.name, c.state, "" if up is None else f"{up:.3f}", count,
                          f"{q['lowest_cm'][0]:.0f}" if q else ""), form)
        row(*cells)
    if any("before_push" in c.result for c in some):
        print("虛頻寫成 3>1 的，是推開前有 3 個、推開後剩 1 個")


def remarks(ends, some, done):
    for c in [*ends, *some]:
        if c.state in ("出錯", "沒結論"):
            word = "要再看一下" if c in ends and c.done else c.state
            print(f"{c.name} {word}：{c.result.get('error') or c.result['why']}"[:140])
    slid = [c.name for c in done if "starts_at" in c.result]
    same = [c.name for c in done if c.verdict == "fail" and c.ts["n_negative"] == 1 and c.sides]
    loose = [c.name for c in done if c.verdict and c.sides
             and c.result.get("tsfind_would_say_connects", False) != (c.verdict == "pass")]
    for title, found in (("一開始就已經是反應物或產物", slid), ("兩側停在同一邊", same),
                         ("照 tsfind 原本的標準，兩側的判斷會相反", loose)):
        if found:
            print(f"{title}：{'、'.join(found)}")


def movers(c, share):
    """Which atoms a mode moves most, and how much of it belongs to the reaction."""
    atoms = {atom for bond in c.ts["bonds"] for atom in bond.split("-")}
    active = [int(atom.lstrip("HCNOSil")) - 1 for atom in atoms]
    return ("、".join(f"{c.symbols[i]}{i + 1} {100 * share[i]:.0f}%" for i in np.argsort(share)[::-1][:4])
            + f"；換鍵的四個原子合計 {100 * share[active].sum():.0f}%")


def details(c):
    print(f"{c.name}（{len(c.symbols)} 個原子）{c.state}：{c.result.get('error') or c.result.get('why', '')}")
    for label, s in sorted(c.result.get("structures", {}).items()):
        print(f"  {label}：{s['E_Ha']:.6f} Ha，受力 {s['fmax']:.5f}，{s['steps']} 步{'' if s['settled'] else '，還沒停'}")
    if not c.ts:
        return
    for title, t in (("推開前", c.result.get("before_push")), ("過渡態", c.ts)):
        if t:
            print(f"  {title}：{t['E_Ha']:.6f} Ha，受力 {t['fmax']:.5f}，離頂點 {abs(t['distance_from_top_A']):.3f} Å，虛頻 "
                  f"{t['n_negative']} 個（{' '.join(f'{v:.0f}' for v in t['lowest_cm'][:6])}）  "
                  + "  ".join(f"{bond} {d:.3f}" for bond, d in t["bonds"].items()))
    a = again(c) if c.done else None
    for k in range(1, a["n"] if a else 0):
        print(f"  多出來的 {c.ts['lowest_cm'][k]:.0f}（用 PySCF 內建的換算是 {a['cm'][k]:.0f}）：{movers(c, a['share'][:, k])}")
    for name, s in c.sides.items():
        end = s["last"]
        print(f"  {name} 走 {end['step']} 步，比過渡態低 {-end['eV_vs_TS']:.3f} eV，受力 {end['fmax']:.5f}，{side(end['bonds'])}  "
              + "  ".join(f"{bond} {d:.3f}" for bond, d in end["bonds"].items()))


def main() -> int:
    ap = argparse.ArgumentParser(description="核對 certify_batch.py 的結果，說明在檔案開頭")
    ap.add_argument("names", nargs="*", metavar="反應或候選", help="只看這幾個的細節，例如 qm10 或 qm10_s0")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="結果在哪裡，預設是這個檔案旁邊的 out/")
    a = ap.parse_args()
    files = sorted(p.stem for p in (HERE / "candidates").glob("*.xyz"))
    if not files:
        ap.error("旁邊沒有 candidates 資料夾。請把這個檔案留在任務包裡執行，結果在別的地方就用 --out 指過去")
    some = [Item(name, a.out) for name in files]
    symbols = {c.reaction: c.symbols for c in some}
    ends = [Item(f"{name}_ends", a.out, symbols[name]) for name in sorted(symbols)]
    if wrong := [n for n in a.names if n not in symbols and n not in {c.name for c in ends + some}]:
        ap.error(f"沒有這個反應或候選：{'、'.join(wrong)}。反應有：{'、'.join(sorted(symbols))}")
    if not any(c.result for c in ends + some):
        ap.error("找不到結果。請用 --out 指到 certify_batch.py 存結果的那個 out 資料夾")
    if a.names:
        for c in ends + some:
            if {c.name, c.reaction} & set(a.names):
                details(c)
        return 0

    for c in some:                              # one computed before its ends has no barrier yet
        zero = next(end.result.get("energies", {}) for end in ends if end.reaction == c.reaction)
        if c.ts and c.ts["barrier_vs_apart_eV"] is None:
            c.ts.update({f"barrier_vs_{which}_eV": (c.ts["E_Ha"] - e) * EV for which, e in zero.items()})
    done = [c for c in some if c.done and c.ts]
    r = {c.name: again(c) for c in done}
    cards = sorted({c.result["versions"].get("gpu", "unknown") for c in ends + some if c.done})
    left = sum(not c.done for c in ends + some)
    print(f"第二批核對　{time.strftime('%m-%d %H:%M')}　算完 {sum(c.done for c in ends)} 個反應的兩端、"
          f"{sum(c.done for c in some)} 個候選　{'、'.join(cards)}".rstrip())
    good = checks(ends, done, r)
    print()
    reactions(ends, some)
    print("單位是 eV。能障從分開的反應物算起。公開資料用的是另一種 DFT，只供對照")
    print()
    started = {c.reaction for c in ends + some if c.result}
    candidates([c for c in some if c.reaction in started])
    remarks(ends, some, done)
    print("結論：" + ("還沒有算完的，看不出來" if not r and not any(c.done for c in ends) else
                    "有「不符」或查不到的，請把整個畫面告訴我們" if not good else
                    "該相符的都相符" + (f"，還有 {left} 項沒算完" if left else "")))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
