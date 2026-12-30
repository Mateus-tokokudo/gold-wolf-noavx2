"""Draws the gold bar of the loading screen and packs its planes into bar.bin
beside this file. Run it again only to change the picture; `bar.rs` puts it
together. Needs numpy, scipy and pillow. Argument: a bold font for the bar's name."""
import math, struct, sys, zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd

W, H = 1920, 1080
Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
FONT = sys.argv[1] if len(sys.argv) > 1 else "C:/Windows/Fonts/segoeuib.ttf"
# The wolf of the logo and its eyes, on 256x256.
WOLF = [(30, 6), (20, 98), (1, 134), (48, 181), (84, 206), (128, 250), (172, 206), (208, 181), (254, 134), (235, 98), (225, 6), (163, 57), (128, 50), (92, 57)]
EYES = [[(67, 120), (107, 136), (81, 149)], [(189, 120), (149, 136), (175, 149)]]

# The signature on the bar: outlines in tenths of a pixel around its middle.
# What turns left is cut out again; the last one is the stroke under it.
SIGN = """
-902,262 -917,260 -925,252 -928,236 -924,218 -861,80 -749,-140 -706,-211 -646,-245 -631,-248 -626,-242 -631,-234 -654,-224 -666,-215 -692,-184 -757,-66 -788,6 -786,15 -756,-6 -722,-23 -664,-44 -646,-44 -637,-34 -636,-12 -644,15 -660,48 -706,118 -765,178 -836,234 -872,253 -902,262
-868,207 -826,195 -787,172 -741,128 -714,89 -693,38 -689,13 -692,-2 -697,-7 -705,-7 -752,14 -796,47 -826,84 -881,194 -879,205 -868,207
-652,534 -703,532 -730,523 -753,508 -765,495 -776,474 -779,448 -775,425 -765,401 -741,371 -620,254 -512,169 -386,90 -377,11 -573,160 -617,184 -638,190 -648,188 -650,182 -646,170 -579,43 -578,13 -560,-1 -523,-20 -500,-26 -495,-25 -494,-21 -559,66 -587,118 -590,130 -587,135 -570,130 -539,111 -435,33 -376,-16 -373,-38 -366,-50 -337,-67 -318,-68 -312,-59 -316,-46 -329,-24 -341,64 -281,37 -261,34 -254,39 -313,71 -329,84 -340,98 -347,115 -374,229 -406,318 -439,384 -477,437 -498,460 -545,496 -596,521 -652,534
-653,515 -608,505 -567,487 -530,460 -497,425 -471,386 -441,322 -420,265 -405,206 -389,113 -507,194 -601,266 -655,316 -714,377 -735,408 -746,438 -745,468 -740,481 -728,496 -711,507 -691,514 -653,515
57,148 37,143 30,136 110,-52 114,-65 110,-69 89,-56 53,-22 -5,41 -43,89 -60,102 -74,108 -81,103 -80,84 -48,-36 -52,-46 -69,-40 -104,-13 -155,37 -249,148 -263,159 -273,158 -276,147 -272,134 -181,-46 -175,-64 -164,-73 -116,-100 -113,-94 -195,43 -45,-88 -30,-97 -16,-96 -8,-85 -5,-66 -21,22 67,-66 109,-103 154,-130 168,-133 180,-130 187,-120 186,-111 85,93 92,101 106,95 201,32 199,53 57,148
256,95 181,100 173,91 184,81 255,67 316,43 310,29 267,-13 252,-35 253,-71 266,-103 284,-126 313,-151 370,-185 422,-200 448,-203 466,-201 477,-192 477,-184 472,-175 452,-164 428,-166 395,-165 360,-155 329,-138 302,-110 289,-77 289,-54 295,-40 348,30 375,21 380,23 380,29 365,45 356,64 344,73 309,85 256,95
502,77 480,77 457,70 439,57 430,41 431,15 439,-11 468,-70 501,-119 544,-172 629,-212 652,-208 661,-201 665,-192 666,-175 658,-152 627,-113 590,-83 555,-62 522,-50 489,-47 476,-22 465,6 463,29 470,48 477,53 487,55 534,40 599,5 635,-22 643,-24 647,-21 644,-13 634,-2 576,42 533,67 502,77
531,-70 563,-82 594,-112 610,-136 619,-155 621,-172 617,-181 601,-183 587,-177 563,-157 545,-136 506,-75 517,-70 531,-70
719,46 702,47 681,42 666,32 658,14 657,-9 663,-39 691,-93 755,-166 792,-198 831,-226 862,-242 893,-252 917,-254 924,-252 927,-246 922,-232 907,-216 878,-220 857,-216 840,-208 806,-182 748,-121 712,-63 701,-31 697,-1 705,18 722,23 747,16 780,0 838,-37 910,-89 914,-83 911,-70 900,-59 825,-4 762,33 719,46
-325,456 -155,368 22,297 142,257 263,222 816,80 905,51 983,20 1016,4 1013,-4 940,22 856,46 373,153 253,184 131,221 10,265 -109,316 -223,377 -330,448
"""


def noise(size, seed, across=None):
    n = nd.gaussian_filter(np.random.RandomState(seed).randn(H, W).astype(np.float32), (size, across or size), mode="wrap")
    return n / n.std()


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def inside(draw, soft=1.3):
    """How many pixels a point is inside of what `draw` fills; less than 0: outside."""
    k = 3
    image = Image.new("L", (W * k, H * k), 0)
    draw(ImageDraw.Draw(image), k)
    a = np.asarray(image) > 127
    d = (nd.distance_transform_edt(a) - nd.distance_transform_edt(~a)) / k
    d = np.asarray(Image.fromarray(d.astype(np.float32)).resize((W, H), Image.BOX))
    return np.where(np.abs(d) < 40, nd.gaussian_filter(d, soft), d)


def shape(points, s, x, y):
    return lambda draw, k: draw.polygon([((a * s + x) * k, (b * s + y) * k) for a, b in points], fill=255)


def wolf(s, x, y):
    eyes = np.maximum(*(inside(shape(eye, s, x, y)) for eye in EYES))
    return np.minimum(inside(shape(WOLF, s, x, y)), -eyes)


def text(words, size, x, y, apart):
    def draw(d, k):
        font = ImageFont.truetype(FONT, size * k)
        left = x * k - (sum(d.textlength(c, font=font) + apart * k for c in words) - apart * k) / 2
        for c in words:
            d.text((left, y * k), c, font=font, fill=255, anchor="lm")
            left += d.textlength(c, font=font) + apart * k
    return draw


def signature(x, y):
    lines = [[tuple(int(v) / 10 for v in p.split(",")) for p in line.split()] for line in SIGN.split("\n") if line]
    turns = lambda line: sum(a * d - b * c for (a, b), (c, d) in zip(line, line[1:] + line[:1])) > 0
    solid = [line for line in lines[:-1] if turns(line)] + lines[-1:]
    def draw(d, k):
        for parts, fill in [(solid, 255), ([line for line in lines[:-1] if not turns(line)], 0)]:
            for line in parts:
                d.polygon([((a + x) * k, (b + y) * k) for a, b in line], fill=fill)
    return draw


def normal(height):
    down, across = np.gradient(height)
    n = np.stack([-across, -down, np.ones_like(height)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def studio(n, blur):
    """What a mirror with these normals sees: a dark room with a few lamps."""
    v = np.stack([-(X - W / 2) / W * 0.84, -(Y - H / 2) / W * 0.84, np.ones_like(X)], -1)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    r = 2 * (n * v).sum(-1, keepdims=True) * n - v
    x, y = r[..., 0], -r[..., 1]
    lamp = lambda u, a, b, s: smooth(a - s, a + s, u) * (1 - smooth(b - s, b + s, u))
    e = 0.030 + 0.05 * smooth(-0.2, 1, y)
    e = e + 3.0 * lamp(x, -0.95, 0.35, 0.10 + blur) * lamp(y, 0.20, 0.78, 0.09 + blur)
    e = e + 1.1 * lamp(x, 0.52, 0.80, 0.05 + blur) * lamp(y, -0.7, 0.75, 0.12 + blur)
    e = e + 0.45 * lamp(x, -0.99, -0.74, 0.05 + blur) * lamp(y, -0.8, 0.3, 0.12 + blur)
    return e + 0.16 * lamp(x, -0.6, 0.6, 0.3) * lamp(y, -0.75, -0.25, 0.12 + blur), smooth(-0.5, 0.6, y)


def stops(light):
    """8.25 stops of light in a byte; `light` of bar.rs is the way back."""
    return np.clip((np.log2(np.maximum(light, 1e-9)) + 6) / 8.25, 0, 1) * 255


def bar():
    cx, cy, w, h = W / 2, H * 0.47, 1240, 600
    d = inside(lambda i, k: i.rounded_rectangle([(cx - w / 2) * k, (cy - h / 2) * k, (cx + w / 2) * k, (cy + h / 2) * k], 54 * k, fill=255))
    d = d + noise(34, 1) * 0.9 + noise(8, 2) * 0.16
    mark = wolf(1.42, cx - 128 * 1.42, cy - 46 - 128 * 1.42)
    name = inside(text("GOLD WOLF", 58, cx, cy + 196, 15), 0.5)
    sign = inside(signature(cx + 442, cy + 122), 0.45)
    height = np.clip(d, 0, 62) * 1.15 - np.clip(d - 50, 0, 12) ** 2 * 0.045
    height = height + noise(95, 3) * 2.0 + noise(26, 4) * 0.30 + noise(5, 5) * 0.018
    height = height - 6 * np.exp(-(((X - cx) / (w * 0.42)) ** 2 + ((Y - cy) / (h * 0.42)) ** 2) ** 2)
    stamp = smooth(-3, 9, mark)
    height = height - stamp * 13 + np.exp(-(((mark + 7) / 5) ** 2)) * 1.6 - smooth(-1.2, 2.2, name) * 3.6
    height = height - smooth(-0.9, 1.9, sign) * 3.4
    height = height + (noise(1.0, 9) * 0.085 + noise(2.4, 12) * 0.10) * stamp + noise(1.2, 10, 16) * 0.013 * (1 - stamp)
    light, up = studio(normal(height), 0.17 + 0.16 * stamp)
    shade = (1 - 0.55 * np.exp(-np.clip(mark, 0, 99) / 9) * stamp) * (1 - 0.35 * smooth(-1, 4, name)) * (1 - 0.55 * smooth(-0.6, 1.2, sign))
    return [(stops((light + 0.10 + 0.16 * up) * shade), 3.0, 1), (smooth(-0.7, 0.7, d) * 255, 0, 1),
            (np.exp(np.clip(d, -999, 0) / 90) * 255, 2.0, 2)]


WAVE = np.array([[(math.sqrt(1 / 8) if u == 0 else 0.5) * math.cos((2 * x + 1) * u * math.pi / 16) for x in range(8)] for u in range(8)])
ORDER = sorted(range(64), key=lambda i: (i // 8 + i % 8, i // 8 if (i // 8 + i % 8) % 2 else i % 8))


def pack(plane, fine, every):
    """`fine` 0: exact, as differences to the left. Else 8x8 blocks of cosines."""
    p = np.clip(np.round(plane), 0, 255)
    if every > 1:
        p = p.reshape(p.shape[0] // every, every, p.shape[1] // every, every).mean((1, 3))
    h, w = p.shape
    if fine == 0:
        p = p.astype(np.uint8)
        d = p.copy()
        d[:, 1:] = p[:, 1:] - p[:, :-1]
        raw = d.tobytes()
    else:
        p = np.pad(p, ((0, -h % 8), (0, -w % 8)), mode="edge") - 128.0
        blocks = p.reshape(p.shape[0] // 8, 8, p.shape[1] // 8, 8).transpose(0, 2, 1, 3)
        c = np.einsum("ui,abij,vj->abuv", WAVE, blocks, WAVE, optimize=True)
        step = fine * (1 + 0.55 * np.add.outer(np.arange(8), np.arange(8)))
        k = np.round(c / step).astype(np.int32).reshape(-1, 64)[:, ORDER]
        k[1:, 0] -= k[:-1, 0].copy()
        k = k.T.reshape(-1)
        long = np.abs(k) > 126
        more = k[long].astype("<i2").tobytes()
        raw = struct.pack("<I", len(more)) + more + np.where(long, -128, k).astype(np.int8).tobytes()
    packed = zlib.compress(raw, 9)
    return struct.pack("<HHBBHII", w, h, every, fine > 0, int(fine * 256), len(raw), len(packed)) + packed


if __name__ == "__main__":
    data = b"".join(pack(*plane) for plane in bar())
    Path(__file__).with_name("bar.bin").write_bytes(data)
    print(len(data), "bytes")
