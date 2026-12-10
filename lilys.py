import cv2
import numpy as np
from math import pi, sin, cos

# ---------------- CONFIGURACIÓN ----------------
MODO = "gif"     # "gif", "mp4", "png" o "vivo" (ventana en tiempo real, ESC para salir)
FPS = 20
CRECER = 6       # segundos que tarda en crecer
EXTRA = 3        # segundos extra con la flor abierta
ESCALA = 0.5     # solo para gif: 0.5 -> 540x680 (más grande = archivo más pesado)
# ------------------------------------------------

W, H = 1080, 1360
AA = cv2.LINE_AA
PINK = (226, 40, 112)
EDGE = (255, 206, 226)
DEEP = (128, 8, 62)
STEM = (50, 140, 75)
LEAF = ((100, 180, 96), (30, 112, 62),
        (10, 58, 38))

yy, xx = np.mgrid[0:H, 0:W]
d = np.hypot(xx - W / 2, yy - H * .4) / 760
g = np.clip(1 - d, 0, 1)[..., None] ** 2
BG = g * [16, 46, 40] + [3, 6, 8]


def ease(t, a, b):
    k = np.clip((t - a) / (b - a), 0, 1)
    return k * k * (3 - 2 * k)


def mix(a, b, k):
    return tuple(int(x + (y - x) * k)
                 for x, y in zip(a, b))


def bez(p0, p1, p2, n=40):
    s = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = map(np.array, (p0, p1, p2))
    return ((1 - s)**2 * p0
            + 2 * s * (1 - s) * p1
            + s * s * p2)


def ip(p):
    return tuple(int(v) for v in p)


def petal(img, c, a, L, w, bend, cols,
          seed, tilt=1., spots=20):
    d = np.array([cos(a), sin(a)])
    o = np.array([-d[1], d[0]]) * bend * L
    p = bez(c, c + d * L * .5 + o, c + d * L + o)
    s = np.linspace(0, 1, len(p))
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    wave = 1 + .1 * np.sin(s * 15 + seed)
    n *= (w * np.sin(pi * s**.7)**.9
          * wave)[:, None]

    def px(q):
        y = c[1] + (q[:, 1] - c[1]) * tilt
        return (np.c_[q[:, 0], y] * 16
                ).astype(np.int32)

    for k in np.linspace(1, .12, 9):
        m = s <= .55 + .45 * k
        a, b = p[m] + n[m] * k, p[m] - n[m] * k
        q = np.vstack([a, b[::-1]])
        j = 1 - k
        col = mix(cols[0], cols[1], j**.7)
        col = mix(col, cols[2], j**3 * .5)
        cv2.fillPoly(img, [px(q)], col, AA, 4)
    vein = mix(cols[1], cols[2], .5)
    for u in (-.6, -.3, .3, .6):
        v = p[2:-6] + n[2:-6] * u
        cv2.polylines(img, [px(v)], False,
                      vein, 1, AA, 4)
    cv2.polylines(img, [px(p[3:-9])], False,
                  cols[0], 2, AA, 4)
    rng = np.random.RandomState(seed)
    for _ in range(spots):
        i = rng.randint(4, 24)
        u = rng.uniform(-.55, .55)
        q = px((p[1] + n[i] * u)[None])[0]
        r = rng.uniform(1.2, 2.8) * 16
        cv2.circle(img, ip(q), int(r),
                   cols[2], -1, AA, 4)


def flower(img, c, R, op, tilt, spin,
           dirn, sd):
    c = np.array(c, float)
    for ring in (0, 1):
        cols = (EDGE, PINK, DEEP)
        if not ring:
            cols = (mix(EDGE, PINK, .25),
                    mix(PINK, DEEP, .3), DEEP)
        for i in range(3):
            f = (i * 120 + ring * 60)
            f *= pi / 180
            dl = (spin + f - dirn + pi)
            dl = dl % (2 * pi) - pi
            a = dirn + .14 * sin(f) * (1 - op)
            a += dl * op
            L = R * (.45 + .55 * op)
            L *= 1 - .06 * (1 - ring)
            petal(img, c, a, L,
                  L * (.2 + .07 * ring),
                  .05 * (-1)**i, cols,
                  sd + i + 3 * ring, tilt)

    if op < .3:
        return
    k = ease(op, .3, 1)
    for i in range(6):
        a = spin + i * pi / 3 + .5
        r = R * .6 * k * (.85 + .15 * (i % 2))
        e = c + [cos(a) * r,
                 sin(a) * r * tilt]
        cv2.line(img, ip(c), ip(e),
                 (170, 215, 120), 4, AA)
        cv2.ellipse(img, ip(e), (17, 7),
                    a * 180 / pi, 0, 360,
                    (150, 64, 26), -1, AA)
    cv2.circle(img, ip(c), int(R * .07),
               (235, 245, 150), -1, AA)


def draw(t, clk=0.):
    img = BG.copy()

    def sw(k):
        x = sin(clk * 1.1 + k) * 6
        y = cos(clk * .9 + k) * 3
        return np.array([x, y])

    F = [((545, 430), 310, .86, .2, -pi / 2,
          .22, .42, .80),
         ((815, 850), 200, .80, .7, -.9,
          .30, .52, .92)]
    buds = [((300, 760), 120, -2.1, .55),
            ((905, 560), 90, -.5, .72)]
    top = np.array(F[0][0]) + sw(0)
    base = (520, 1345)
    stem = bez(base, (430, 900), top, 60)
    n = int(60 * ease(t, 0, .26))
    for j in range(1, n):
        col = mix((30, 110, 60),
                  (70, 160, 85), j / 60)
        cv2.line(img, ip(stem[j - 1]),
                 ip(stem[j]), col,
                 int(14 - j * .12), AA)
    for j, s in enumerate(np.linspace(.07, .8, 11)):
        s0 = .04 + .25 * s
        u = ease(t, s0, s0 + .13)
        if u <= 0:
            continue
        side = 1 if j % 2 else -1
        a = -pi / 2 + side * (1.15 - .3 * s)
        a += sin(clk + j) * .03
        L = 330 * (1 - .5 * s) * u
        petal(img, stem[int(s * 59)], a, L,
              L * .1, -side * .16, LEAF,
              j, 1., 0)
    for (c, R, a, at), o in zip(buds, (.3, .38)):
        k = ease(t, o, o + .2)
        c = np.array(c) + sw(c[0])
        if k > 0:
            s0 = stem[int(at * 59)]
            m = (s0 + c) / 2 + [0, 60]
            ped = bez(s0, m, c).astype(np.int32)
            cv2.polylines(img, [ped], False,
                          STEM, 7, AA)
            flower(img, c, R * k, .08 * k,
                   .9, 9, a, 40)
    for q, f in enumerate(F):
        c, R, tl, sp, dr, a0, o0, ol = f
        c = np.array(c) + sw(q)
        k = ease(t, a0, a0 + .2)        # aparece como capullo
        op = ease(t, o0, o0 + .3)       # luego se abre
        if k <= 0:
            continue
        if q:
            s0 = stem[int(.42 * 59)]
            ped = bez(s0, (700, 1050), c)
            ped = ped.astype(np.int32)
            cv2.polylines(img, [ped], False,
                          STEM, 8, AA)
        sp += sin(clk * .8) * .03
        flower(img, c, R * k, op, tl, sp,
               dr, 10 + 7 * q)
    small = cv2.resize(img, (W // 4, H // 4))
    blur = cv2.GaussianBlur(small, (0, 0), 6)
    glow = cv2.resize(blur, (W, H))
    img = np.clip(img + glow * .32, 0, 255)
    if t > .5:
        rng = np.random.RandomState(7)
        for i in range(70):
            x = rng.uniform(0, W)
            y = rng.uniform(0, H)
            v = rng.uniform(8, 30)
            r = 2 + rng.uniform(0, 2)
            r *= .6 + .4 * sin(clk * 3 + i)
            x += 25 * sin(clk * .7 + i)
            y = (y - clk * v) % H
            cv2.circle(img, (int(x), int(y)),
                       int(r), (255, 232, 170),
                       -1, AA)
    return img.astype(np.uint8)


def main():
    total = (CRECER + EXTRA) * FPS

    if MODO == "png":
        out = draw(1.0, 0.0)
        cv2.imwrite("lily.png", out[:, :, ::-1])
        print("guardado lily.png")
        return

    video = None
    frames = []
    if MODO == "mp4":
        video = cv2.VideoWriter("lily.mp4",
                                cv2.VideoWriter_fourcc(*"mp4v"),
                                FPS, (W, H))

    for f in range(total):
        clk = f / FPS
        t = min(clk / CRECER, 1.0)
        img = draw(t, clk)                 # sale en RGB

        if MODO == "gif":
            img = cv2.resize(img, (int(W * ESCALA), int(H * ESCALA)),
                             interpolation=cv2.INTER_AREA)
            frames.append(img)
        elif MODO == "mp4":
            video.write(img[:, :, ::-1])   # OpenCV espera BGR
        elif MODO == "vivo":
            cv2.imshow("lily", cv2.resize(img[:, :, ::-1],
                                          (W // 2, H // 2)))
            if cv2.waitKey(1000 // FPS) == 27:
                break
        print(f"frame {f + 1}/{total}", end="\r")

    print()
    if MODO == "gif":
        import imageio.v3 as iio
        iio.imwrite("lily.gif", frames,
                    duration=1000 // FPS, loop=0)
        print("guardado lily.gif")
    elif MODO == "mp4":
        video.release()
        print("guardado lily.mp4")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()