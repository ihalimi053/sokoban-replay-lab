const $ = (id) => document.getElementById(id);
const shapes = {
  left: '<path d="m15 5-7 7 7 7"/>',
  right: '<path d="m9 5 7 7-7 7"/>',
  down: '<path d="m6 9 6 6 6-6"/>',
  check: '<circle cx="12" cy="12" r="9"/><path d="m8 12 2.7 2.7L16 9"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  chip: '<rect x="5" y="5" width="14" height="14" rx="3"/><path d="M9 2v3m6-3v3m7 4h-3m0 6h3M9 22v-3m6 3v-3M2 9h3m-3 6h3"/><rect x="9" y="9" width="6" height="6" rx="1"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-9v.3"/>',
  keyboard:
    '<rect x="1.5" y="5" width="21" height="14" rx="3"/><path d="M5.5 9h.1m4 0h.1m4 0h.1m4 0h.1m-12.4 3h.1m4 0h.1m4 0h.1m4 0h.1M8 15.3h8"/>',
  route:
    '<circle cx="5" cy="6" r="2.7"/><circle cx="19" cy="18" r="2.7"/><path d="M8 6h9a3 3 0 0 1 0 6H7a3 3 0 0 0 0 6h9"/>',
  mute: '<path d="M3 9h4l5-5v16l-5-5H3zm13 1 5 5m0-5-5 5"/>',
  volume: '<path d="M3 9h4l5-5v16l-5-5H3zm13-1a5 5 0 0 1 0 8m3-11a9.5 9.5 0 0 1 0 14"/>',
  expand: '<path d="M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5"/>',
  shrink: '<path d="M9 4v5H4m16 0h-5V4M4 15h5v5m6 0v-5h5"/>',
  play: '<path d="M6.5 4.8Q6.5 3 8.5 4l12 7q1.6 1 0 2l-12 7q-2 1-2-.8Z" fill="currentColor"/>',
  pause: '<path d="M7.5 5v14m9-14v14" stroke-width="4"/>',
  restart: '<path d="M3 11a9 9 0 1 1 2 7M3 4v7h7" stroke-width="2.3"/>',
  skipLeft:
    '<path d="M5 5v14" stroke-width="2.5"/><path d="m19 5-11 7 11 7z" fill="currentColor"/>',
  skipRight:
    '<path d="M19 5v14" stroke-width="2.5"/><path d="m5 5 11 7-11 7z" fill="currentColor"/>',
  x: '<path d="m6 6 12 12M18 6 6 18"/>',
  arrow: '<path d="M4 12h16m-7-7 7 7-7 7"/>',
  queue: '<path d="M3 5h17M3 11h9M3 17h6m6-5v8l6-4z"/>',
};
const svg = (k, angle = 0) =>
  '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" style="transform:rotate(' +
  angle +
  'deg)">' +
  shapes[k] +
  "</svg>";
document.querySelectorAll("[data-icon]").forEach((el) => (el.innerHTML = svg(el.dataset.icon)));
$("logo").src = Art.icon("crate");
$("targetIcon").src = Art.icon("crate");
document.querySelector('link[rel="icon"]').href = $("logo").src;
const levels = archive.levels,
  seeds = archive.seeds;
const number = (x) => String(x).padStart(2, "0");
const dir = { L: "left", R: "right", U: "up", D: "down" };
const angle = { L: 180, R: 0, U: -90, D: 90 };
const outcomes = (r) => (r.solved ? "Solved" : "Timed out");
const endLabel = (r) => r.actions.length + (r.actions.length === 1 ? " move" : " moves");
const tag = (name, attrs, html) => {
  const b = document.createElement(name);
  for (const [key, val] of Object.entries(attrs)) b.setAttribute(key, val);
  b.innerHTML = html;
  return b;
};
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
let idx = 25,
  seed = 0,
  step = 0,
  speed = 1,
  playing = false,
  path = false,
  sound = false,
  auto = false;
let paint,
  timer,
  animation,
  context,
  blink = false,
  activeRun;
const frame = (k) => (k ? activeRun.frames[k - 1] : levels[idx].board);
const duration = () => 720 / speed;
const all = levels.flatMap((l) => l.runs);
$("totals").textContent = all.filter((r) => r.solved).length + " / " + all.length + " solved";
function map() {
  levels.forEach((l, i) => {
    const summary = l.runs.map((r, s) => "Seed " + (s + 1) + " · " + outcomes(r)).join(", ");
    const title = "Level " + number(i + 1) + " — " + summary;
    const dots = l.runs.map((r) => '<b class="' + (r.solved ? "" : "bad") + '"></b>').join("");
    const tile = tag(
      "button",
      { title, "aria-label": title },
      number(i + 1) + '<span class="marks">' + dots + "</span>",
    );
    tile.onclick = () => select(i, seed, 0, true);
    $("map").append(tile);
  });
}
function populate() {
  const name = "Level " + number(idx + 1);
  $("levelName").textContent = name;
  $("seedLabel").textContent = name;
  $("activeSeed").textContent = "Seed " + (seed + 1);
  $("previous").disabled = idx === 0;
  $("next").disabled = idx === levels.length - 1;
  [...$("map").children].forEach((b, i) => b.setAttribute("aria-current", i === idx));
  levels[idx].runs.forEach((r, i) => {
    let b = $("runs").children[i];
    if (!b) {
      b = tag("button", { class: "run" }, "");
      b.onclick = () => select(idx, i);
      $("runs").append(b);
    }
    b.title = "Training seed " + seeds[i];
    b.setAttribute("aria-pressed", i === seed);
    b.setAttribute(
      "aria-label",
      "Seed " + (i + 1) + ", " + seeds[i] + ", " + outcomes(r) + ", " + endLabel(r),
    );
    b.innerHTML =
      '<span class="radio"></span>Seed ' +
      (i + 1) +
      '<span class="num">' +
      endLabel(r) +
      '</span><span class="outcome ' +
      (r.solved ? "" : "lost") +
      '">' +
      svg(r.solved ? "check" : "clock") +
      outcomes(r) +
      "</span>";
  });
  $("steps").replaceChildren();
  [...activeRun.actions].forEach((a, i) => {
    const msg = "Move " + (i + 1) + " · " + dir[a] + " · " + activeRun.events[i];
    const b = tag(
      "button",
      { title: msg, class: activeRun.events[i], "aria-label": msg },
      svg("arrow", angle[a]),
    );
    b.onclick = () => jump(i + 1);
    $("steps").append(b);
  });
  $("steps").scrollLeft = 0;
  $("seek").max = activeRun.actions.length;
  $("length").textContent = activeRun.actions.length;
}
function draw(k, t = 1) {
  const last = frame(step),
    event = activeRun.events[step - 1];
  paint({
    from: frame(k),
    to: last,
    t,
    move: activeRun.actions[step - 1] || "D",
    blink,
    path: path ? [levels[idx].board, ...activeRun.frames.slice(0, step)].map(Art.player) : null,
    blocked: event === "blocked",
    walking: k !== step,
  });
}
function redraw() {
  if (!$("board").clientWidth || !$("board").clientHeight) {
    paint = () => {};
    return;
  }
  cancelAnimationFrame(animation);
  paint = Art.scene($("board"), levels[idx].board);
  draw(step);
  animation = 0;
}
function travel(prev) {
  cancelAnimationFrame(animation);
  if (reduced.matches || Math.abs(step - prev) !== 1) {
    draw(step);
    animation = 0;
    return;
  }
  const start = performance.now(),
    ms = Math.min(280, duration() * 0.58);
  const update = (now) => {
    const q = Math.max(0, Math.min(1, (now - start) / ms));
    draw(prev, q * q * (3 - 2 * q));
    animation = q < 1 ? requestAnimationFrame(update) : 0;
  };
  animation = requestAnimationFrame(update);
}
function label() {
  const finished = step === activeRun.actions.length;
  const action = playing ? "Pause" : finished ? "Replay" : "Play";
  $("play").setAttribute("aria-label", action);
  $("play").title = action + " (Space)";
  $("play").innerHTML = svg(playing ? "pause" : finished ? "restart" : "play");
}
// Keep the exact move bookmarkable without flooding browser history during scrubs.
let bookmarkTimer,
  lastBookmark = -Infinity;
function bookmark() {
  clearTimeout(bookmarkTimer);
  const remaining = 350 - (performance.now() - lastBookmark);
  if (remaining > 0) {
    bookmarkTimer = setTimeout(bookmark, remaining);
    return;
  }
  lastBookmark = performance.now();
  // Embedded viewers may disallow changing the URL.
  try {
    history.replaceState(null, "", "#level=" + (idx + 1) + "&seed=" + (seed + 1) + "&move=" + step);
  } catch {}
}
function sync() {
  const max = activeRun.actions.length;
  const record = activeRun.events[step - 1];
  const finished = step === max;
  $("position").textContent = step;
  $("seek").value = step;
  $("seek").style.setProperty("--done", (100 * step) / max + "%");
  $("seek").setAttribute("aria-valuetext", "Move " + step + " of " + max);
  $("prevMove").disabled = step === 0;
  $("nextMove").disabled = finished;
  const total = Art.coords(frame(step), "$*").length,
    filled = Art.coords(frame(step), "*").length;
  $("progress").textContent = filled + " / " + total;
  $("progress").parentNode.setAttribute("aria-label", filled + " of " + total + " crates on goals");
  $("result").hidden = !finished;
  $("result").classList.toggle("lost", !activeRun.solved);
  $("result").innerHTML = finished
    ? svg(activeRun.solved ? "check" : "clock") + outcomes(activeRun)
    : "";
  const d = dir[activeRun.actions[step - 1]];
  const title =
    step === 0
      ? "Ready to play"
      : record === "blocked"
        ? "Blocked · " + d
        : record === "pushed"
          ? "Pushed " + d
          : "Moved " + d;
  $("event").textContent = title;
  $("event").className = "event " + (record === "pushed" ? "push" : record || "");
  const agent = Art.player(frame(step));
  $("board").setAttribute(
    "aria-label",
    "Level " +
      (idx + 1) +
      ", seed " +
      (seed + 1) +
      ", move " +
      step +
      " of " +
      max +
      ". " +
      title +
      ". Agent at column " +
      (agent.x + 1) +
      ", row " +
      (agent.y + 1) +
      ". " +
      filled +
      " of " +
      total +
      " crates on goals.",
  );
  [...$("steps").children].forEach((b, i) => {
    b.classList.toggle("current", i === step - 1);
    b.classList.toggle("past", i < step - 1);
    b.setAttribute("aria-current", i === step - 1 ? "step" : "false");
  });
  const steps = $("steps"),
    focus = steps.children[Math.max(0, step - 1)];
  const r = focus.getBoundingClientRect(),
    area = steps.getBoundingClientRect();
  if (step === 0) steps.scrollLeft = 0;
  else if (r.left < area.left + 2 || r.right > area.right - 2)
    steps.scrollLeft += r.left - area.left + 0.5 * (r.width - area.width);
  label();
  bookmark();
}
function select(i, s, k = 0, fromMap = false) {
  pause();
  idx = Math.max(0, Math.min(i, levels.length - 1));
  seed = s;
  activeRun = levels[idx].runs[seed];
  step = Math.max(0, Math.min(k, activeRun.actions.length));
  populate();
  redraw();
  sync();
  if (fromMap && matchMedia("(max-width:900px)").matches)
    $("viewer").scrollIntoView({
      block: "start",
      behavior: reduced.matches ? "instant" : "smooth",
    });
}
function cue() {
  if (!sound || !context) return;
  const type = activeRun.events[step - 1];
  const win = activeRun.solved && step === activeRun.actions.length;
  const tones = win
    ? [392, 523, 659]
    : type === "pushed"
      ? [180, 245]
      : type === "blocked"
        ? [92]
        : [310];
  tones.forEach((hz, i) => {
    const node = context.createOscillator(),
      amp = context.createGain(),
      now = context.currentTime + i * 0.09;
    node.type = "triangle";
    node.frequency.setValueAtTime(hz, now);
    node.frequency.linearRampToValueAtTime(hz * (win ? 1 : 0.68), now + 0.08);
    amp.gain.setValueAtTime(0.0001, now);
    amp.gain.exponentialRampToValueAtTime(0.1, now + 0.009);
    amp.gain.exponentialRampToValueAtTime(0.0001, now + (win ? 0.3 : 0.11));
    node.connect(amp).connect(context.destination);
    node.start(now);
    node.stop(now + 0.32);
  });
}
function change(k, animate = true) {
  const prev = step;
  step = Math.max(0, Math.min(k, activeRun.actions.length));
  if (step === activeRun.actions.length && (!auto || atLast())) pause();
  if (animate && step > prev) cue();
  travel(animate ? prev : step);
  sync();
}
function pause() {
  clearTimeout(timer);
  playing = false;
  if (activeRun) label();
}
function jump(k, animate = true) {
  pause();
  change(k, animate);
}
const atLast = () => idx === levels.length - 1 && seed === seeds.length - 1;
function schedule(ms) {
  clearTimeout(timer);
  timer = setTimeout(() => {
    if (!playing) return;
    if (step === activeRun.actions.length) {
      if (!auto || atLast()) {
        pause();
        return;
      }
      select(idx + (seed === seeds.length - 1 ? 1 : 0), (seed + 1) % seeds.length);
      play();
      return;
    }
    change(step + 1);
    if (playing) schedule(step === activeRun.actions.length ? 1100 : duration());
  }, ms);
}
function play() {
  if (playing) {
    pause();
    return;
  }
  if (step === activeRun.actions.length) change(0, false);
  playing = true;
  label();
  schedule(Math.min(350, duration()));
}
function togglePath() {
  path = !path;
  $("path").setAttribute("aria-pressed", path);
  $("path").title = (path ? "Hide" : "Show") + " the agent’s path (P)";
  if (!animation) draw(step);
}
function expand() {
  const on = document.body.classList.toggle("expanded");
  $("expand").innerHTML = svg(on ? "shrink" : "expand");
  $("expand").title = (on ? "Exit expanded view" : "Expand viewer") + " (F)";
  $("expand").setAttribute("aria-label", $("expand").title);
  $("expand").setAttribute("aria-pressed", on);
  document.querySelector("aside").inert = on;
  document.querySelector("header").inert = on;
  requestAnimationFrame(redraw);
}
function dialog(title, copy) {
  pause();
  $("dialogTitle").textContent = title;
  $("copy").innerHTML = copy;
  $("info").showModal();
}
function about() {
  dialog(
    "About the agent",
    "<p>These are recorded moves by a PufferLib policy trained with imitation learning and PPO. Each seed trained a separate agent. All three tried the same 40 validation levels.</p><p>Each attempt allows 40 moves, including blocked moves. The agent solves a level when every crate rests on a goal. A timeout means it used its move budget.</p><p>Seed 1 · " +
      seeds[0] +
      "<br>Seed 2 · " +
      seeds[1] +
      "<br>Seed 3 · " +
      seeds[2] +
      "</p>",
  );
}
function help() {
  const keys = [
    ["Play or pause", "Space / K"],
    ["Step back or forward", "← →"],
    ["Previous or next level", "↑ ↓"],
    ["Choose a seed", "1 2 3"],
    ["Jump to start or end", "Home / End"],
    ["Toggle path", "P"],
    ["Expand or restore", "F"],
    ["Show shortcuts", "?"],
  ];
  dialog(
    "Replay controls",
    '<p class="tilekey">' +
      ["agent", "crate", "goal"]
        .map((k) => '<img alt="" src="' + Art.icon(k) + '">' + k[0].toUpperCase() + k.slice(1))
        .join("") +
      "</p><p>Click any arrow to jump to that move. A gold line marks a push. Red arrows mark blocked moves. Auto-next plays the remaining seeds, then advances to the next level.</p>" +
      keys
        .map(([name, key]) => '<div class="shortcut">' + name + "<kbd>" + key + "</kbd></div>")
        .join(""),
  );
}
$("previous").onclick = () => select(idx - 1, seed);
$("next").onclick = () => select(idx + 1, seed);
$("prevMove").onclick = () => jump(step - 1);
$("nextMove").onclick = () => jump(step + 1);
$("seek").oninput = (e) => jump(+e.target.value, false);
$("seek").onpointerdown = pause;
$("play").onclick = $("stage").onclick = play;
$("autonext").onclick = () => {
  auto = !auto;
  $("autonext").setAttribute("aria-pressed", auto);
  if (!auto && step === activeRun.actions.length) pause();
};
$("path").onclick = togglePath;
$("expand").onclick = expand;
$("speed").onchange = (e) => {
  speed = Number(e.target.value);
  $("speedText").textContent = speed + "×";
  if (playing) schedule(duration());
};
$("about").onclick = about;
$("help").onclick = help;
$("close").onclick = () => $("info").close();
$("info").onclick = (e) => {
  if (e.target !== $("info")) return;
  const r = e.target.getBoundingClientRect();
  if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
    $("info").close();
};
$("mapInfo").onclick = () =>
  dialog(
    "Reading the level map",
    "<p>Each level has three marks. From left to right they show the results for seeds 1, 2 and 3. Green means solved and coral means the agent timed out.</p><p>Select a level, then pick an attempt to watch its moves. The highlighted tile is the current level.</p>",
  );
$("sound").onclick = () => {
  if (!window.AudioContext) {
    dialog(
      "Sound unavailable",
      "<p>This browser does not support Web Audio. Replays are still available without sound.</p>",
    );
    return;
  }
  if (!context) context = new AudioContext();
  if (context.state === "suspended") context.resume();
  sound = !sound;
  $("sound").setAttribute("aria-pressed", sound);
  $("sound").title = sound ? "Mute sound" : "Turn sound on";
  $("sound").innerHTML = svg(sound ? "volume" : "mute");
  if (sound) cue();
};
document.addEventListener("keydown", (e) => {
  if (e.altKey || e.metaKey || e.ctrlKey || $("info").open) return;
  const key = e.key.toLowerCase();
  if (key === "escape" && document.body.classList.contains("expanded")) {
    expand();
    return;
  }
  if (e.target.tagName === "SELECT" || (e.target.tagName === "INPUT" && key !== " ")) return;
  if (key === " " && e.target.matches("button:focus-visible") && e.target.id !== "play") return;
  const keys = {
    " ": play,
    k: play,
    arrowright: () => jump(step + 1),
    arrowleft: () => jump(step - 1),
    arrowup: () => select(idx - 1, seed),
    arrowdown: () => select(idx + 1, seed),
    home: () => jump(0, false),
    end: () => jump(activeRun.actions.length, false),
    p: togglePath,
    f: expand,
    "?": help,
  };
  if (["1", "2", "3"].includes(key)) select(idx, +key - 1);
  if (Object.hasOwn(keys, key)) {
    e.preventDefault();
    if (!e.repeat || key.startsWith("arrow")) keys[key]();
  }
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});
function restore() {
  clearTimeout(bookmarkTimer);
  const p = new URLSearchParams(location.hash.slice(1));
  const read = (field, lo, hi, defaultVal) => {
    const num = Number(p.get(field));
    return Number.isInteger(num) && num >= lo && num <= hi ? num : defaultVal;
  };
  select(read("level", 1, 40, 26) - 1, read("seed", 1, 3, 1) - 1, read("move", 0, 40));
}
map();
restore();
window.addEventListener("hashchange", restore);
new ResizeObserver(redraw).observe($("stage"));
if (!reduced.matches)
  setInterval(() => {
    if (document.hidden || animation || $("info").open) return;
    blink = true;
    draw(step);
    setTimeout(() => {
      blink = false;
      if (!animation) draw(step);
    }, 120);
  }, 4100);
