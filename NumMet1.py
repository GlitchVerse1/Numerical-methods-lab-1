import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time
import math

K = 500

# полный диапазон
def count_naive(a, b, c):
    N = 0
    for y in range(b):
        r = 1
        for i in range(y):
            r = r * a % b
        if r == c: N += 1
    return N

def count_fastpow(a, b, c):
    return sum(1 for y in range(b) if pow(a, y, b) == c)

def count_iter(a, b, c):
    N = 0
    r = 1 % b
    for y in range(b):
        if r == c: N += 1
        r = r * a % b
    return N

def proverka():
    assert(count_naive(2,7,4) == count_fastpow(2,7,4) == count_iter(2,7,4) == 2)
    assert(count_naive(2,7,3) == count_fastpow(2,7,3) == count_iter(2,7,3) == 0)
    assert(count_naive(3,11,1) == count_fastpow(3,11,1) == count_iter(3,11,1) == 3)
    assert(count_naive(0,7,0) == count_fastpow(0,7,0) == count_iter(0,7,0) == 6)
    assert(count_naive(0,7,1) == count_fastpow(0,7,1) == count_iter(0,7,1) == 1)
    print('ok')

# разреженная модель
def yset(b, k=K):
    return sorted({i * (b - 1) // (k - 1) for i in range(k)})

def count_sp_naive(a, b, c):
    N = 0
    for y in yset(b):
        r = 1
        for i in range(y):
            r = r * a % b
        if r == c:
            N += 1
    return N

def count_sp_fastpow(a, b, c):
    return sum(1 for y in yset(b) if pow(a, y, b) == c)

def count_sp_iter(a, b, c):
    ys = set(yset(b))
    N = 0
    r = 1 % b
    for y in range(b):
        if y in ys and r == c: N += 1
        r = r * a % b
    return N

# чувствительность и kappa_lab
def neighbors(a, b, c):
    res = [("a+1", ((a+1) % b, b, c)), ("a-1", ((a-1) % b, b, c)), ("c+1", (a, b, (c+1) % b)), ("c-1", (a, b, (c-1) % b))]
    for db, lab in [(1, "b+1"), (-1, "b-1")]:
        b2 = b + db
        if b2 >= 2: res.append((lab, (a % b2, b2, c % b2)))
    return res

def delta(p, p2):
    return max(abs(u2 - u) / max(abs(u), 1) for u, u2 in zip(p, p2))

def S(p, p2, model=count_iter):
    d = delta(p, p2)
    return None if d == 0 else abs(model(*p2) - model(*p)) / max(model(*p), 1) / d

def kappa(p, model=count_iter):
    best = (0.0, None, None)
    for lab, p2 in neighbors(*p):
        s = S(p, p2, model)
        if s is not None and s > best[0]: best = (s, lab, p2)
    return best

# замеры времени
def measure(fn, args, reps=10):
    t0 = time.perf_counter()
    fn(*args)
    dt = time.perf_counter() - t0
    if dt >= 0.2:
        return dt
    t0 = time.perf_counter()
    for i in range(reps):
        fn(*args)
    return (time.perf_counter() - t0) / reps

# наклон МНК в log-log
def slope(xs, ys):
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    mx, my = sum(lx)/len(lx), sum(ly)/len(ly)
    return sum((x-mx)*(y-my) for x, y in zip(lx, ly)) / sum((x-mx)**2 for x in lx)

# мини-исследование b<=50
def mini_study(bmax=50):
    total = n0 = nge2 = changed = 0
    hist = {}
    per_b = {}
    top = []
    stable = []
    for b in range(2, bmax + 1):
        ch = 0
        for a in range(b):
            for c in range(b):
                p = (a, b, c)
                x = count_iter(*p)
                total += 1
                hist[x] = hist.get(x, 0) + 1
                if x == 0: n0 += 1
                if x >= 2: nge2 += 1
                k = 0.0
                any_ch = False
                for lab, p2 in neighbors(*p):
                    d = delta(p, p2)
                    if d == 0:
                        continue
                    x2 = count_iter(*p2)
                    if x2 != x:
                        any_ch = True
                    s = abs(x2 - x) / max(x, 1) / d
                    if s > k:
                        k = s
                if any_ch:
                    ch += 1
                    changed += 1
                top.append((k, p, x))
                if k == 0:
                    stable.append((p, x))
        per_b[b] = ch / (b * b)
    top.sort(key=lambda t: -t[0])
    return total, n0, nge2, hist, per_b, top, stable

# графики
def plot_full_timing():
    bs = [100, 300, 1000, 3000, 10000]
    tn = [measure(count_naive, (2, b, 1)) for b in bs]
    tf = [measure(count_fastpow, (2, b, 1)) for b in bs]
    ti = [measure(count_iter, (2, b, 1)) for b in bs]
    print("наклоны:", round(slope(bs, tn), 3), round(slope(bs, tf), 3), round(slope(bs, ti), 3))
    print("naive/iter при b=10^4:", round(tn[-1] / ti[-1]))

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.loglog(bs, tn, "o-", label="count_naive")
    ax.loglog(bs, tf, "s-", label="count_fastpow")
    ax.loglog(bs, ti, "^-", label="count_iter")
    ax.scatter([1e5], [tn[-1] * 100], marker="*", s=200, color="red",
               label="naive b=10^5 (экстраполяция)")

    ax.set_xlabel("b (размер задачи)")
    ax.set_ylabel("Время (секунды)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.savefig("fig1_full_timing.png", dpi=130)


def plot_histogram_N():
    total, n0, nge2, hist, per_b, top, stable = mini_study()

    fig, ax = plt.subplots(figsize=(8, 4.5))

    keys = sorted(hist.keys())
    vals = [hist[k] for k in keys]

    ax.bar(keys, vals, width=0.9, color="steelblue")
    ax.set_yscale("log")

    ax.set_xlabel("N (число решений)")
    ax.set_ylabel("Количество точек (лог. шкала)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.savefig("fig2_hist_N.png", dpi=130)


def plot_fraction_changed():
    total, n0, nge2, hist, per_b, top, stable = mini_study()

    fig, ax = plt.subplots(figsize=(8, 4.5))

    keys = sorted(per_b.keys())
    vals = [per_b[k] for k in keys]

    ax.plot(keys, vals, "o-", color="darkgreen")

    ax.set_ylim(0, 1.05)

    ax.set_xlabel("b (модуль)")
    ax.set_ylabel("Доля точек с ΔN ≠ 0")
    ax.grid(True, alpha=0.3)
    fig.savefig("fig3_fraction.png", dpi=130)


def plot_sparse_timing():
    bsp = [1e3, 1e5, 1e7, 1e9, 1e12, 1e15]
    t_fast = [measure(count_sp_fastpow, (2, int(b), 1)) for b in bsp]
    rate_naive = 58.7e-9
    rate_iter = 77.6e-9

    t_naive_calc = [rate_naive * (K * b / 2) for b in bsp]
    t_iter_calc = [rate_iter * b for b in bsp]

    t_naive_meas = [measure(count_sp_naive, (2, int(b), 1)) for b in bsp[:2]]
    t_iter_meas = [measure(count_sp_iter, (2, int(b), 1)) for b in bsp[:3]]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.loglog(bsp[:2], t_naive_meas, "o-", color="orange", label="sp_naive (замер)")
    ax.loglog(bsp[1:], t_naive_calc[1:], "s--", color="orange", alpha=0.5, label="sp_naive (экстрап.)")

    ax.loglog(bsp, t_fast, "D-", color="blue", label="sp_fastpow (замер)")

    ax.loglog(bsp[:3], t_iter_meas, "^-", color="purple", label="sp_iter (замер)")
    ax.loglog(bsp[2:], t_iter_calc[2:], "^--", color="purple", alpha=0.5, label="sp_iter (экстрап.)")

    ax.axhline(60, color="red", linestyle=":", linewidth=2, label="Лимит 60 сек (не выполнять)")

    ax.set_xlabel("b (размер задачи)")
    ax.set_ylabel("Время (секунды)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)

    fig.savefig("fig4_sparse_timing.png", dpi=130)


if __name__ == "__main__":
    print("Проверка корректности")
    proverka()

    print("Оценка числа обусловленности")
    for p in [(2, 7, 4), (2, 7, 3), (3, 11, 1), (0, 7, 0), (0, 7, 1), (1, 50, 2), (2, 32, 1), (8, 33, 0), (3, 8, 7),
              (5, 50, 1)]:
        k_val, k_lab, k_p2 = kappa(p)
        print(f"p={p}, N={count_iter(*p)}, kappa={k_val:.2f} (возмущение: {k_lab})")

    print("Разреженная модель")
    for b in [10 ** 6, 10 ** 9, 10 ** 12]:
        k_val, k_lab, k_p2 = kappa((2, b, 1), count_sp_fastpow)
        print(f"sparse b={b}, N={count_sp_fastpow(2, b, 1)}, kappa={k_val:.2e} (возмущение: {k_lab})")

    plot_full_timing()
    plot_histogram_N()
    plot_fraction_changed()
    plot_sparse_timing()