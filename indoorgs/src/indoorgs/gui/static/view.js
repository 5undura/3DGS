// Top-down floor plan canvas: coordinate transforms, grid, zoom/pan, room drawing. Plan coordinates: x right, y up (meters)
import { roomPoly } from './model.js';
import { T } from './util.js';

export class PlanView {
  constructor(canvas) {
    this.c = canvas; this.g = canvas.getContext('2d');
    this.scale = 30; this.ox = 200; this.oy = 300;     // screen px per m, screen position of the origin
    this.bg = null;                                      // {img, x, y, pxPerM, opacity}
    this.draw = () => {};
    this.handler = null;                                 // {down(w, ev) -> {move, up} | null, hover(w, ev)}
    this.panMode = () => false;                          // pan tool or Space held: left drag pans
    new ResizeObserver(() => this.resize()).observe(canvas);
    canvas.addEventListener('wheel', e => this.wheel(e), { passive: false });
    canvas.addEventListener('pointerdown', e => this.down(e));
    canvas.addEventListener('pointermove', e => { if (!this.drag && this.handler?.hover) this.handler.hover(this.toWorld(e), e); });
    canvas.addEventListener('contextmenu', e => e.preventDefault());
  }
  resize() {
    const r = this.c.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    if (!r.width) return;
    this.c.width = r.width * dpr; this.c.height = r.height * dpr;
    this.w = r.width; this.h = r.height; this.dpr = dpr;
    this.redraw();
  }
  sx(x) { return this.ox + x * this.scale; }
  sy(y) { return this.oy - y * this.scale; }
  toWorld(e) {
    const r = this.c.getBoundingClientRect();
    return [(e.clientX - r.left - this.ox) / this.scale, (this.oy - (e.clientY - r.top)) / this.scale];
  }
  px(m) { return m * this.scale; }
  fit(pts) {
    if (!this.w) { requestAnimationFrame(() => this.fit(pts)); return; }
    if (!pts.length) pts = [[-5, -5], [5, 5]];
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    this.scale = Math.max(2, Math.min(400, 0.85 * Math.min(this.w / Math.max(x1 - x0, 1), this.h / Math.max(y1 - y0, 1))));
    this.ox = this.w / 2 - (x0 + x1) / 2 * this.scale; this.oy = this.h / 2 + (y0 + y1) / 2 * this.scale;
    this.redraw();
  }
  wheel(e) {
    e.preventDefault();
    const r = this.c.getBoundingClientRect();
    this.zoomAt(e.clientX - r.left, e.clientY - r.top, Math.exp(-e.deltaY * 0.0015));
  }
  zoomAt(mx, my, k) {
    const ns = Math.max(2, Math.min(800, this.scale * k));
    this.ox = mx - (mx - this.ox) * ns / this.scale; this.oy = my - (my - this.oy) * ns / this.scale;
    this.scale = ns; this.redraw();
  }
  zoom(k) { this.zoomAt(this.w / 2, this.h / 2, k); }
  down(e) {
    this.c.setPointerCapture(e.pointerId);
    let act = null;
    if (e.button === 0 && this.handler && !this.panMode()) act = this.handler.down(this.toWorld(e), e);
    if (!act) {                                          // empty area / middle or right button: pan
      const sx = e.clientX, sy = e.clientY, ox = this.ox, oy = this.oy;
      act = { move: (w, ev) => { this.ox = ox + ev.clientX - sx; this.oy = oy + ev.clientY - sy; this.redraw(); } };
      this.c.style.cursor = 'grabbing';
    }
    this.drag = act;
    const mv = ev => act.move?.(this.toWorld(ev), ev);
    const up = ev => {
      this.c.removeEventListener('pointermove', mv); this.c.removeEventListener('pointerup', up); this.c.removeEventListener('pointercancel', up);
      this.drag = null; this.c.style.cursor = this.cursor || ''; act.up?.(this.toWorld(ev), ev); this.redraw();
    };
    this.c.addEventListener('pointermove', mv);
    this.c.addEventListener('pointerup', up);
    this.c.addEventListener('pointercancel', up);       // touch scroll, lost capture: end the drag like a release
  }
  redraw() {
    if (!this.w) return;
    const g = this.g;
    g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    g.clearRect(0, 0, this.w, this.h);
    this.drawBg(); this.drawGrid(); this.draw(g);
  }
  drawBg() {
    const b = this.bg;
    if (!b?.img || !b.opacity) return;
    const g = this.g, wm = b.img.naturalWidth / b.pxPerM, hm = b.img.naturalHeight / b.pxPerM;
    g.globalAlpha = b.opacity;
    if (!b.color) g.filter = 'grayscale(1)';            // plan image in grayscale (so lines and routes stand out)
    // image bottom-left = (x, y)
    g.drawImage(b.img, this.sx(b.x), this.sy(b.y + hm), this.px(wm), this.px(hm));
    g.globalAlpha = 1; g.filter = 'none';
  }
  drawGrid() {
    const g = this.g, s = this.scale;
    const step = s > 120 ? 0.1 : s > 25 ? 1 : 5;
    const major = step === 0.1 ? 1 : step === 1 ? 5 : 25;
    const x0 = Math.floor(-this.ox / s / step) * step, x1 = (this.w - this.ox) / s;
    const y0 = Math.floor((this.oy - this.h) / s / step) * step, y1 = this.oy / s;
    g.lineWidth = 1;
    for (let pass = 0; pass < 2; pass++) {
      g.strokeStyle = pass ? T.gridMajor : T.grid;
      g.beginPath();
      for (let x = x0; x <= x1; x += step) {
        const isMajor = Math.abs(x / major - Math.round(x / major)) < 1e-6;
        if (isMajor !== !!pass) continue;
        const X = Math.round(this.sx(x)) + .5; g.moveTo(X, 0); g.lineTo(X, this.h);
      }
      for (let y = y0; y <= y1; y += step) {
        const isMajor = Math.abs(y / major - Math.round(y / major)) < 1e-6;
        if (isMajor !== !!pass) continue;
        const Y = Math.round(this.sy(y)) + .5; g.moveTo(0, Y); g.lineTo(this.w, Y);
      }
      g.stroke();
    }
    // origin axes (muted: a guide, not a warning)
    const ax = Math.round(this.sx(0)) + .5, ay = Math.round(this.sy(0)) + .5;
    g.strokeStyle = T.axisX; g.beginPath(); g.moveTo(0, ay); g.lineTo(this.w, ay); g.stroke();
    g.strokeStyle = T.axisY; g.beginPath(); g.moveTo(ax, 0); g.lineTo(ax, this.h); g.stroke();
    // scale bar
    const len = [0.5, 1, 2, 5, 10, 20].find(v => v * s >= 60) || 50;
    g.fillStyle = T.scale; g.fillRect(this.w - 20 - len * s, this.h - 22, len * s, 2);
    g.font = '11px system-ui'; g.textAlign = 'right'; g.fillText(`${len} m`, this.w - 20, this.h - 28);
  }
  // text with background-colored outline (readable over lines). Caller sets color, font, alignment
  label(text, x, y) {
    const g = this.g;
    g.save(); g.lineWidth = 3; g.lineJoin = 'round'; g.strokeStyle = T.bg; g.strokeText(text, x, y); g.restore();
    g.fillText(text, x, y);
  }
  poly(pts) {
    const g = this.g; g.beginPath();
    pts.forEach(([x, y], i) => i ? g.lineTo(this.sx(x), this.sy(y)) : g.moveTo(this.sx(x), this.sy(y)));
    g.closePath();
  }
  // rooms. opt: {selected, dim}
  rooms(rooms, opt = {}) {
    const g = this.g;
    for (const r of rooms) {
      const pts = roomPoly(r), sel = r === opt.selected;
      this.poly(pts);
      g.fillStyle = sel ? T.selFill : opt.dim ? T.roomFillDim : T.roomFill;
      g.fill();
      g.lineWidth = sel ? 2 : 1.5; g.strokeStyle = sel ? T.sel : opt.dim ? T.roomDim : T.room; g.stroke();
      // name at the room's top-left corner, clear of the route and checkpoints that run through the middle
      g.fillStyle = sel ? T.sel : opt.dim ? T.labelDim : T.label; g.font = '12px system-ui';
      const xs = pts.map(p => this.sx(p[0])), ys = pts.map(p => this.sy(p[1]));
      const x0 = Math.min(...xs), y0 = Math.min(...ys), w = Math.max(...xs) - x0, h = Math.max(...ys) - y0;
      const name = r.name || r.id, tw = g.measureText(name).width;
      if (w > tw + 12 && h > 24 && (r.kind !== 'box' || Math.abs(r.yaw || 0) < 1)) { g.textAlign = 'left'; this.label(name, x0 + 6, y0 + 16); }
      else if (w > 24) {
        const cx = pts.reduce((a, p) => a + p[0], 0) / pts.length, cy = pts.reduce((a, p) => a + p[1], 0) / pts.length;
        g.textAlign = 'center'; this.label(name, this.sx(cx), this.sy(cy));
      }
    }
  }
  door(d, poly, sel) {
    // doors: thick line along the wall, door width long
    const g = this.g;
    let dir = [1, 0];
    if (poly) {
      let best = Infinity;
      for (let i = 0; i < poly.length; i++) {
        const a = poly[i], b = poly[(i + 1) % poly.length];
        const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy);
        if (!L) continue;
        const dist = Math.abs((d.center[0] - a[0]) * dy - (d.center[1] - a[1]) * dx) / L;
        if (dist < best) { best = dist; dir = [dx / L, dy / L]; }
      }
    }
    const h = d.width / 2, [cx, cy] = d.center;
    g.lineCap = 'butt'; g.lineWidth = 6; g.strokeStyle = T.bg;
    g.beginPath(); g.moveTo(this.sx(cx - dir[0] * h), this.sy(cy - dir[1] * h)); g.lineTo(this.sx(cx + dir[0] * h), this.sy(cy + dir[1] * h)); g.stroke();
    g.lineWidth = sel ? 4 : 3; g.strokeStyle = sel ? T.sel : T.door; g.stroke();
    for (const k of [-1, 1]) {
      const ex = cx + k * dir[0] * h, ey = cy + k * dir[1] * h;
      g.lineWidth = 1.5; g.beginPath();
      g.moveTo(this.sx(ex - dir[1] * .15), this.sy(ey + dir[0] * .15)); g.lineTo(this.sx(ex + dir[1] * .15), this.sy(ey - dir[0] * .15)); g.stroke();
    }
  }
}
