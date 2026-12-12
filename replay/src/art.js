// Original 32-pixel sprites. Only the artwork is procedural. Every position comes
// from an archived frame, including steps where the agent could not move.
const Art = (() => {
  const T = 32,
    tau = Math.PI * 2;
  let g, rand;
  function seed(value) {
    rand = () => {
      value = (Math.imul(1664525, value) + 1013904223) | 0;
      return (value >>> 0) / 4294967296;
    };
  }
  const n = (k) => Math.floor(rand() * k),
    pick = (a) => a[n(a.length)];
  function rect(x, y, w, h, color) {
    g.fillStyle = color;
    g.fillRect(Math.round(x), Math.round(y), w, h);
  }
  function box(x, y, w, h, c, r = 1) {
    rect(x + r, y, w - r * 2, h, c);
    for (let i = 0; i < r; i++)
      (rect(x + i, y + r - i, 1, h - 2 * (r - i), c),
        rect(x + w - 1 - i, y + r - i, 1, h - 2 * (r - i), c));
  }
  function oval(x, y, w, h, c) {
    for (let i = -h; i <= h; i++) {
      const a = Math.round(w * Math.sqrt(1 - (i * i) / (h * h + 0.3)));
      rect(x - a, y + i, 1 + 2 * a, 1, c);
    }
  }
  function glow(x, y, r, color) {
    let a = g.createRadialGradient(x, y, 0, x, y, r);
    a.addColorStop(0, color);
    a.addColorStop(1, color.slice(0, 7) + "00");
    g.fillStyle = a;
    g.fillRect(x - r, y - r, r * 2, r * 2);
  }
  function line(x, y, X, Y, c, w = 1) {
    let d = Math.max(1, Math.abs(X - x), Math.abs(Y - y));
    for (let i = 0; i <= d; i++) rect(x + ((X - x) * i) / d, y + ((Y - y) * i) / d, w, w, c);
  }
  function surface(w, h) {
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    g = canvas.getContext("2d");
    g.imageSmoothingEnabled = false;
    return canvas;
  }
  // A screen, an antenna and two boots give the courier a distinct silhouette.
  function robot(x, y, facing = "D", stride = 0, blink = false) {
    const dir = facing === "R" ? 1 : facing === "L" ? -1 : 0;
    const ink = "#111d28",
      shadow = "#738b97",
      light = "#fff9dc";
    oval(x + 16, y + 28, 13, 3, "#332f3280");
    for (let i of [0, 1]) {
      const p = x + 8 + i * 10,
        q = y + 24 + (i === 0 ? stride : -stride);
      box(p - 1, q, 8, 6, ink);
      rect(p, q + 1, 6, 3, shadow);
      rect(p, q + 1, 5, 1, light);
    }
    box(x + 6, y + 16, 20, 11, ink, 2);
    box(x + 8, y + 18, 16, 7, shadow);
    rect(x + 9, y + 19, 14, 4, light);
    rect(x + 14 + dir * 2, y + 20, 4, 4, "#ae5928");
    rect(x + 14 + dir * 2, y + 20, 4, 2, "#ffbc39");
    for (let i of [0, 1]) {
      const p = x + 3 + i * 20,
        q = y + 15 + (i === 0 ? -stride : stride);
      box(p, q, 6, 10, ink);
      rect(p + 1, q + 1, 4, 6, shadow);
      rect(p + 1, q + 1, 4, 4, light);
    }
    const a = x + 16 + dir * 3;
    rect(a - 1, y - 1, 3, 6, ink);
    box(a - 3, y - 4, 7, 6, ink);
    box(a - 2, y - 3, 5, 4, "#ff9824");
    rect(a - 1, y - 3, 2, 2, "#ffe788");
    box(x + 2, y + 8, 28, 9, ink, 2);
    rect(x + 3, y + 10, 26, 5, "#e3a343");
    box(x + 4, y + 2, 24, 18, ink, 3);
    box(x + 5, y + 3, 22, 16, shadow, 3);
    box(x + 5, y + 3, 22, 13, "#d6dfd7", 3);
    box(x + 6, y + 3, 19, 9, light, 2);
    rect(x + 9, y + 3, 12, 1, "white");
    const sx = x + 7 + dir * 2,
      sy = y + 7 + (facing === "U" ? -2 : 0);
    box(sx - 1, sy - 1, 20, 12, "#465f71", 3);
    box(sx, sy, 18, 10, ink, 2);
    rect(sx + 2, sy + 1, 13, 1, "#294754");
    rect(sx + 1, sy + 2, 2, 1, "#637b80");
    for (let i of [0, 1]) {
      const xx = sx + 4 + i * 7 + dir;
      rect(xx, sy + 3, 3, blink ? 1 : 5, "#30ddd9");
      rect(xx, sy + 3, 2, blink ? 1 : 4, "#acfff1");
    }
  }
  function crate(x, y, on, mini = false) {
    const ink = on ? "#18372d" : "#522916",
      deep = on ? "#247453" : "#88431c",
      wood = on ? "#3cad76" : "#c46c23",
      panel = on ? "#62c784" : "#e68e30",
      face = on ? "#84eba1" : "#ffb745",
      lit = on ? "#d9ffcb" : "#ffe394";
    if (!mini) oval(x + 16, y + 28, 15, 4, "#3d302771");
    box(x + 1, y, 30, 31, ink, 2);
    box(x + 2, y + 1, 28, 29, deep);
    box(x + 2, y + 1, 28, 26, face);
    rect(x + 4, y + 2, 24, 1, lit);
    rect(x + 3, y + 4, 26, 2, wood);
    rect(x + 3, y + 5, 26, 1, ink);
    rect(x + 3, y + 6, 26, 21, deep);
    rect(x + 4, y + 6, 23, 19, wood);
    for (let j = 0; j < 4; j++) {
      rect(x + 6 + j * 5, y + 8, 4, 16, panel);
      rect(x + 7 + j * 5, y + 9 + (j % 3), 1, 8, wood);
      rect(x + 6 + j * 5, y + 21, 4, 3, wood);
    }
    for (let i of [-1, 1]) {
      const a = x + 14 - 9 * i,
        b = x + 14 + 9 * i;
      line(a, y + 8, b, y + 23, deep, 4);
      line(a, y + 7, b, y + 22, face, 4);
      line(a, y + 7, b, y + 22, lit);
    }
    for (let i of [3, 25]) {
      rect(x + i, y + 6, 4, 21, face);
      rect(x + i, y + 6, 1, 21, lit);
    }
    for (let j of [6, 24]) {
      rect(x + 3, y + j, 26, 4, face);
      rect(x + 3, y + j, 26, 1, lit);
      for (let i of [4, 26]) rect(x + i, y + j + 1, 2, 2, deep);
    }
    rect(x + 4, y + 28, 24, 1, wood);
    if (on) {
      box(x + 8, y + 10, 16, 13, ink, 3);
      line(x + 11, y + 15, x + 14, y + 18, lit, 2);
      line(x + 14, y + 18, x + 20, y + 12, lit, 2);
    }
  }
  function target(x, y) {
    oval(x + 16, y + 17, 11, 10, "#fbe6a7");
    oval(x + 16, y + 16, 11, 10, "#914536");
    oval(x + 16, y + 16, 10, 9, "#f3774c");
    oval(x + 16, y + 16, 8, 7, "#ffad6c");
    oval(x + 16, y + 16, 7, 6, "#b5583b");
    oval(x + 16, y + 17, 7, 5, "#da8455");
    line(x + 13, y + 13, x + 18, y + 18, "#ffe5a1", 2);
    line(x + 18, y + 13, x + 13, y + 18, "#ffe5a1", 2);
  }
  function ground(x, y) {
    rect(x, y, T, T, "#87765c");
    const c = pick(["#d6b989", "#d8ba8d", "#d1b387", "#d7bb90"]);
    box(x, y, 31, 31, c);
    rect(x + 1, y, 28, 1, "#ead09c");
    rect(x, y + 2, 1, 27, "#e6c997");
    rect(x + 2, y + 30, 27, 1, "#b59a72");
    rect(x + 30, y + 1, 1, 29, "#bea378");
    for (let i = 0; i < 18; i++) {
      const p = x + n(26) + 2,
        q = y + n(26) + 2;
      rect(p, q, 1 + n(3), 1 + n(2), pick(["#ceaf82", "#e2c398", "#b99b734d", "#e3c99f"]));
    }
    if (n(4) === 1) {
      const p = x + 5 + n(16);
      line(p, y, p + 3, y + 3, "#ae946f");
      line(p + 3, y + 3, p + 2, y + 6, "#ae946f");
    }
  }
  function moss(x, y, k) {
    for (let i = 0; i < k; i++) {
      const px = x + n(9) - 4,
        py = y + n(5) - 2;
      rect(px, py, 3, 3, "#32513b");
      rect(px, py, 3, 2, pick(["#709845", "#82a953", "#547844"]));
      rect(px, py, 2, 1, pick(["#a9c964", "#98b461", "#789f50"]));
    }
  }
  function wall(x, y, rim) {
    y -= 5;
    box(x, y + 1, 32, 37, "#172b31", 2);
    box(x + 1, y + 4, 30, 32, "#364954", 1);
    rect(x + 2, y + 29, 28, 6, "#52616a");
    rect(x + 3, y + 34, 27, 1, "#384b53");
    rect(x + 2, y + 28, 1, 6, "#708080");
    rect(x + 25, y + 31, 3, 3, "#47575f");
    box(x, y, 32, 31, "#283e43", 2);
    box(x + 1, y + 1, 30, 29, "#596869", 2);
    box(x + 1, y + 1, 29, 27, "#b2bda9", 2);
    const tone = pick(["#819493", "#8a9c97", "#839692", "#899894", "#809390"]);
    box(x + 2, y + 3, 27, 25, tone, 1);
    rect(x + 4, y + 1, 23, 1, "#c2c9ac");
    rect(x + 3, y + 26, 25, 2, "#718583");
    rect(x + 29, y + 4, 1, 22, "#71807e");
    for (let i = 0; i < 16; i++) {
      const a = x + 3 + n(22),
        b = y + 4 + n(20);
      rect(a, b, 1 + n(4), 1 + n(2), pick(["#7b8f8c", "#93a59c", "#8da099", "#718685", "#859794"]));
    }
    for (let j = 0; j < 3; j++) {
      let dx = x + n(24) + 3,
        dy = y + 25 + n(3);
      rect(dx, dy, 3, 1, "#657a7a");
      rect(dx + 1, dy + 1, 1, 1, "#91a399");
    }
    if (n(3) === 0) {
      const a = x + 5 + n(14);
      line(a, y, a + 4, y + 4, "#526c6b");
      line(a + 4, y + 4, a + 2, y + 7, "#526c6b");
      line(a + 3, y + 7, a + 6, y + 10, "#6b7b74");
    }
    if (rim && n(5) !== 0) {
      const a = x + 6 + n(20);
      moss(a, y + 3, 12);
      if (n(3) === 0) moss(a + 2, y + 6, 6);
    }
    if (n(6) === 0) moss(x + 4 + n(21), y + 26, 5);
  }
  // Nested clumps of leaves, ferns and lanterns form a shaded woodland clearing.
  function tuft(x, y, s, shade) {
    let dim = ["#122925", "#18372d", "#255038", "#386039", "#608148"],
      clear = ["#123029", "#1b4735", "#336342", "#538044", "#8aaa50"];
    let p = shade ? dim : clear;
    oval(x, y + 1, s, Math.ceil(s * 0.6), p[0]);
    for (let i = 0; i < s * 2; i++) {
      let dx = n(2 * s) - s,
        dy = n(s) - s * 0.7;
      if (Math.abs(dx) + Math.abs(dy) * 0.6 > s) continue;
      const k = n(2) + 1;
      let a = x + dx,
        b = y + dy,
        w = 2 + n(4);
      box(a, b, w + 1, 4, p[k]);
      rect(a + 1, b - 1, w - 1, 2, p[k + 1]);
      if (n(4) === 0) rect(a + 1, b - 1, 2, 1, p[k + 2]);
    }
  }
  function fern(x, y, s) {
    for (let i = -2; i <= 2; i++) {
      const h = n(s) + s * 0.6;
      for (let j = 0; j < h; j++) {
        let a = x + Math.round(j * i * 0.47),
          b = y - j + Math.round(((j * j) / h) * Math.abs(i) * 0.29);
        rect(a, b, 1, 2, "#254731");
        if (j % 3 === 0) rect(a - 1, b, 3, 2, "#42723b");
        if (j > h - 3) rect(a, b, 2, 1, "#779b49");
      }
    }
  }
  function lamp(x, y) {
    glow(x, y, 42, "#f18c223b");
    box(x - 8, y + 1, 17, 20, "#122321", 2);
    rect(x - 6, y + 5, 13, 13, "#3c4030");
    rect(x - 4, y + 6, 2, 11, "#635337");
    rect(x + 2, y + 9, 2, 9, "#514632");
    box(x - 9, y, 19, 7, "#523c29", 1);
    rect(x - 8, y + 1, 17, 2, "#9b6335");
    box(x - 6, y - 11, 13, 14, "#251f1a");
    rect(x - 4, y - 10, 9, 11, "#ff8023");
    rect(x - 3, y - 9, 7, 9, "#ffc130");
    rect(x - 1, y - 8, 3, 7, "#fff0a2");
    rect(x - 7, y - 12, 15, 2, "#402e21");
    rect(x - 5, y - 14, 11, 2, "#513927");
    rect(x - 2, y - 16, 5, 2, "#52452c");
    glow(x, y - 5, 19, "#ffab267d");
    glow(x, y - 5, 10, "#ffe5526b");
  }
  function backdrop(W, H, bx, by, bw, bh) {
    const bg = surface(W, H);
    seed(3804);
    rect(0, 0, W, H, "#192f2a");
    function distance(x, y) {
      return Math.hypot(Math.max(bx - x, x - bx - bw, 0), Math.max(by - y, y - by - bh, 0));
    }
    for (let i = 0; i < (W * H) / 19; i++) {
      let x = n(W),
        y = n(H);
      rect(x, y, 1 + n(6), 1 + n(3), pick(["#223b2d", "#1f372d", "#152b27", "#234030", "#304331"]));
    }
    for (let i = 0; i < (W * H) / 145; i++) {
      let x = n(W),
        y = n(H);
      const d = distance(x, y);
      if (d < 5) continue;
      if (d > 22 && n(9) < 5) tuft(x, y, 5 + n(12), true);
      else if (n(3) === 0) fern(x, y, 4 + n(8));
      else if (n(3) === 0) {
        box(x, y, 7, 5, "#132521");
        box(x + 1, y, 6, 3, "#435044");
        rect(x + 2, y, 3, 1, "#65725b");
      }
    }
    for (let side of [-1, 1]) {
      const edge = side < 0 ? bx : bx + bw;
      for (let i = 0; i < 14; i++) {
        let x = edge + side * (6 + n(23)),
          y = by + n(bh + 10);
        if (i % 3) tuft(x, y, 5 + n(8), n(3));
        else fern(x, y, 7 + n(5));
      }
      for (let i = 0; i < 6; i++) {
        const x = edge + side * (10 + n(37)),
          y = by + n(bh);
        for (let j = 0; j < 2; j++) {
          let a = x + n(10),
            b = y + n(7);
          rect(a, b, 2, 4, "#d4af72");
          box(a - 2, b - 2, 6, 4, "#c96038");
          rect(a - 1, b - 2, 3, 1, "#ffb057");
        }
      }
    }
    for (let i = 0; i < (W * H) / 710; i++) {
      let x = n(W),
        y = n(H);
      if (distance(x, y) < 4) continue;
      rect(x, y, 1, 2, "#a2ac4d");
      glow(x, y, 4, "#bfc94225");
    }
    for (let i = 0; i < 4; i++) {
      let xx = i % 2 === 0 ? bx : bx + bw,
        yy = i < 2 ? by : by + bh;
      for (let j = 0; j < 5; j++) tuft(xx + n(18) - 9, yy + n(13) - 6, 7 + n(10), n(2));
    }
    let vignette = g.createRadialGradient(
      W / 2,
      H / 2,
      Math.min(bw, bh) * 0.35,
      W / 2,
      H / 2,
      Math.max(H * 0.78, W * 0.55),
    );
    vignette.addColorStop(0, "#0618192b");
    vignette.addColorStop(0.56, "#06171b7d");
    vignette.addColorStop(1, "#051416d9");
    g.fillStyle = vignette;
    g.fillRect(0, 0, W, H);
    if (bx >= 31) {
      lamp(bx - Math.min(48, Math.round(bx * 0.55)), by + bh * 0.33);
      lamp(bx + bw + Math.min(48, Math.round(bx * 0.55)), by + bh * 0.67);
    }
    box(bx - 3, by + 2, bw + 6, bh + 6, "#05161980", 4);
    return bg;
  }
  function coords(board, chars) {
    const a = [];
    board.split("\n").forEach((r, y) =>
      [...r].forEach((c, x) => {
        if (chars.includes(c)) a.push({ x, y });
      }),
    );
    return a;
  }
  const player = (b) => coords(b, "@+")[0];
  const same = (a, b) => a.x === b.x && a.y === b.y;
  function icon(type) {
    let c = surface(32, 36);
    if (type === "crate") crate(0, 3, false, true);
    else if (type === "agent") robot(0, 4);
    else target(0, 2);
    return c.toDataURL();
  }
  // The forest depends only on board dimensions and viewport, not the puzzle.
  let forest, forestKey;
  function scene(canvas, board) {
    const rows = board.split("\n"),
      width = rows[0].length,
      height = rows.length;
    const bw = width * T,
      bh = height * T;
    const ratio = canvas.clientWidth / Math.max(canvas.clientHeight, 1);
    const H = Math.ceil(Math.max((bh + 38) / 2, (bw + 28) / ratio / 2)) * 2,
      W = Math.round((H * ratio) / 2) * 2;
    const bx = (W - bw) / 2,
      by = (H - bh) / 2 + 2;
    const key = [W, H, bw, bh].join(",");
    if (forestKey !== key) {
      forest = backdrop(W, H, bx, by, bw, bh);
      forestKey = key;
    }
    const bg = surface(W, H);
    g.drawImage(forest, 0, 0);
    seed(720);
    const each = (fn) =>
      rows.forEach((r, y) => [...r].forEach((v, x) => fn(bx + x * T, by + y * T, v, x, y)));
    each((x, y, c, i, j) => {
      if (c === "#") return;
      ground(x, y);
      if (rows[j - 1][i] === "#") {
        rect(x, y, T, 6, "#38343533");
        rect(x, y, T, 2, "#352d2940");
      }
      if (rows[j][i - 1] === "#") rect(x, y, 3, T, "#493d3329");
      if (".+*".includes(c)) target(x, y);
    });
    each((x, y, c, i, j) => {
      if (c === "#") wall(x, y, i === 0 || j === 0 || i === width - 1 || j === height - 1);
    });
    for (let i = 0; i < width; i++) {
      if (i === 0 || i === width - 1 || n(3) === 0) moss(bx + i * T + 8 + n(18), by + bh - 2, 13);
    }
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext("2d");
    const goals = coords(board, ".*+");
    return ({ from, to, t, move, path, blink, blocked, walking }) => {
      g = ctx;
      g.imageSmoothingEnabled = false;
      g.drawImage(bg, 0, 0);
      if (path?.length > 1) {
        for (let i = 1; i < path.length; i++) {
          let { x, y } = path[i - 1],
            next = path[i];
          for (let a = 0; a < 4; a++) {
            const px = bx + 15 + x * T + (next.x - x) * 8 * a,
              py = by + 15 + y * T + (next.y - y) * 8 * a;
            box(px - 1, py - 1, 5, 5, "#254442ba");
            rect(px, py, 3, 3, "#97f3dc");
          }
        }
      }
      const old = coords(from, "$*"),
        current = coords(to, "$*");
      const departure = old.find((a) => !current.some((b) => same(a, b)));
      for (const dest of current) {
        const src = old.some((a) => same(a, dest)) ? dest : departure;
        const on = goals.some((a) => same(a, t > 0.85 ? dest : src));
        const x = Math.round(bx + (src.x + (dest.x - src.x) * t) * T),
          y = Math.round(by + (src.y + (dest.y - src.y) * t) * T);
        if (on) glow(x + 16, y + 16, 24, "#98ff9b77");
        crate(x, y, on);
      }
      const src = player(from),
        dest = player(to),
        d = Math.sin(t * Math.PI);
      const x =
        bx +
        (src.x + (dest.x - src.x) * t) * T +
        (blocked ? d * 4 * ({ L: -1, R: 1 }[move] || 0) : 0);
      const y =
        by +
        (src.y + (dest.y - src.y) * t) * T +
        (blocked ? d * 4 * ({ U: -1, D: 1 }[move] || 0) : -d * 1.5);
      robot(
        Math.round(x),
        Math.round(y),
        move,
        walking ? Math.round(Math.sin(t * tau) * 2) : 0,
        blink,
      );
    };
  }
  return { scene, icon, coords, player };
})();
