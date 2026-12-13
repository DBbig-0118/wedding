/* PhotoLook v2 — 사진 → 캐릭터 꾸미기
 *
 * 파이프라인
 *   1. 얼굴 인식 (face-api: 얼굴 상자 + 68개 점)             … 얼굴이 어디 있는지부터 찾는다
 *   2. 눈 기준 좌표계 (기울어진 얼굴, 가까이/멀리 찍은 사진도 같은 비율로 계산)
 *   3. 부위별 샘플링 (뺨 / 이마 위 / 얼굴 옆 / 턱 아래)       … 사진 가운데 고정 영역을 읽지 않는다
 *   4. 피부·배경 제거 후 Lab 색공간에서 군집(k-means) → 팔레트와 가장 가까운 색 매칭
 *   5. 머리 길이·앞머리, 안경, 표정은 랜드마크와 에지로 추정
 *   6. 결과 + 못 읽은 항목 보고
 *
 * 사진은 이 기기 안에서만 분석하고, 저장하거나 전송하지 않아요.
 */
(function () {
'use strict';
var SRC = (document.currentScript && document.currentScript.src) || '';
var BASE = SRC.replace(/[^\/]*$/, '');
var MODELS = BASE + 'models';

/* ───────── 색 유틸 (sRGB → CIELAB) ───────── */
var lin = function (v) { v /= 255; return v <= .04045 ? v / 12.92 : Math.pow((v + .055) / 1.055, 2.4); };
function rgb2lab(r, g, b) {
  r = lin(r); g = lin(g); b = lin(b);
  var x = (r * .4124564 + g * .3575761 + b * .1804375) / .95047,
      y = (r * .2126729 + g * .7151522 + b * .072175),
      z = (r * .0193339 + g * .119192 + b * .9503041) / 1.08883;
  var f = function (t) { return t > .008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116; };
  x = f(x); y = f(y); z = f(z);
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
}
var hex2lab = function (h) { var n = parseInt(h.slice(1), 16); return rgb2lab(n >> 16, n >> 8 & 255, n & 255); };
var dE = function (p, q, wl, wc) { wl = wl == null ? 1 : wl; wc = wc == null ? 1 : wc; return Math.hypot((p[0] - q[0]) * wl, (p[1] - q[1]) * wc, (p[2] - q[2]) * wc); };
var chroma = function (l) { return Math.hypot(l[1], l[2]); };

function mean(labs) {
  var L = 0, A = 0, B = 0, n = labs.length;
  if (!n) return null;
  for (var i = 0; i < n; i++) { L += labs[i][0]; A += labs[i][1]; B += labs[i][2]; }
  return [L / n, A / n, B / n];
}
/* 밝기 양끝(하이라이트·그림자)을 버리고 평균 */
function trimmedMean(labs, lo, hi) {
  if (!labs.length) return null;
  var s = labs.slice().sort(function (p, q) { return p[0] - q[0]; });
  var a = Math.floor(s.length * (lo == null ? .2 : lo)), b = Math.max(a + 1, Math.ceil(s.length * (hi == null ? .8 : hi)));
  return mean(s.slice(a, b));
}
/* Lab k-means (k=3). 가장 큰 덩어리가 그 부위의 대표색 */
function dominant(labs, k) {
  k = k || 3;
  if (labs.length < 12) return labs.length ? { lab: trimmedMean(labs), share: 1 } : null;
  var pts = labs;
  if (pts.length > 1600) { var st = pts.length / 1600; pts = []; for (var i = 0; i < 1600; i++) pts.push(labs[Math.floor(i * st)]); }
  var sorted = pts.slice().sort(function (p, q) { return p[0] - q[0]; });
  var cs = [sorted[Math.floor(sorted.length * .1)], sorted[Math.floor(sorted.length * .5)], sorted[Math.floor(sorted.length * .9)]].slice(0, k).map(function (c) { return c.slice(); });
  var asg = new Array(pts.length).fill(0);
  for (var it = 0; it < 7; it++) {
    for (var i2 = 0; i2 < pts.length; i2++) {
      var best = 0, bd = 1e9;
      for (var c = 0; c < cs.length; c++) { var d = dE(pts[i2], cs[c]); if (d < bd) { bd = d; best = c; } }
      asg[i2] = best;
    }
    for (var c2 = 0; c2 < cs.length; c2++) {
      var m = mean(pts.filter(function (_, j) { return asg[j] === c2; }));
      if (m) cs[c2] = m;
    }
  }
  var cnt = cs.map(function () { return 0; });
  asg.forEach(function (a) { cnt[a]++; });
  var top = 0; cnt.forEach(function (n, i) { if (n > cnt[top]) top = i; });
  return { lab: cs[top], share: cnt[top] / pts.length };
}
function nearest(lab, pal, wl, only, wc) {
  var best = -1, bd = 1e9;
  for (var i = 0; i < pal.length; i++) {
    if (only && only.indexOf(i) < 0) continue;
    var d = dE(lab, pal[i], wl, wc);
    if (d < bd) { bd = d; best = i; }
  }
  return best;
}

/* ───────── 모델 로딩 (처음 한 번만) ───────── */
var boot = null;
function loadScript(src) {
  return new Promise(function (ok, no) {
    var s = document.createElement('script');
    s.src = src; s.onload = ok; s.onerror = function () { no(new Error('lib')); };
    document.head.appendChild(s);
  });
}
function init() {
  if (boot) return boot;
  boot = (async function () {
    if (!window.faceapi) await loadScript(BASE + 'face-api.min.js');
    var fa = window.faceapi;
    await fa.tf.ready();
    await Promise.all([
      fa.nets.tinyFaceDetector.loadFromUri(MODELS),
      fa.nets.faceLandmark68Net.loadFromUri(MODELS)
    ]);
    return fa;
  })();
  boot.catch(function () { boot = null; });
  return boot;
}

/* ───────── 사진 읽기 (EXIF 회전 반영, 긴 변 1280px) ───────── */
async function toCanvas(file, max) {
  var bmp;
  try { bmp = await createImageBitmap(file, { imageOrientation: 'from-image' }); }
  catch (e) {
    var url = URL.createObjectURL(file);
    bmp = new Image();
    await new Promise(function (ok, no) { bmp.onload = ok; bmp.onerror = no; bmp.src = url; });
    URL.revokeObjectURL(url);
  }
  var w = bmp.width, h = bmp.height, k = Math.min(1, max / Math.max(w, h));
  var cv = document.createElement('canvas');
  cv.width = Math.max(1, Math.round(w * k)); cv.height = Math.max(1, Math.round(h * k));
  cv.getContext('2d', { willReadFrequently: true }).drawImage(bmp, 0, 0, cv.width, cv.height);
  if (bmp.close) bmp.close();
  return cv;
}

/* ───────── 얼굴 찾기 ─────────
 * 정면·적당한 밝기면 한 번에 찾고, 못 찾으면 (1) 밝기 보정 (2) 좌우로 기울여서 다시 찾는다.
 * 찾은 얼굴과 함께 "그 얼굴이 찾아진 캔버스"를 돌려준다(기울인 경우 그 캔버스로 이후 분석). */
function exposed(cv) {
  var c = document.createElement('canvas'); c.width = cv.width; c.height = cv.height;
  var g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(cv, 0, 0);
  var im = g.getImageData(0, 0, c.width, c.height), d = im.data, sum = 0, n = 0;
  for (var i = 0; i < d.length; i += 16) { sum += d[i] * .299 + d[i + 1] * .587 + d[i + 2] * .114; n++; }
  var m = sum / n, k = Math.max(.6, Math.min(2.6, 125 / Math.max(m, 1)));
  if (Math.abs(k - 1) < .15) return null;
  var lut = new Uint8Array(256); for (var j = 0; j < 256; j++) lut[j] = Math.min(255, Math.round(255 * Math.pow(j / 255, 1 / Math.sqrt(k))));
  for (var p = 0; p < d.length; p += 4) { d[p] = lut[d[p]]; d[p + 1] = lut[d[p + 1]]; d[p + 2] = lut[d[p + 2]]; }
  g.putImageData(im, 0, 0); return c;
}
function rotated(cv, deg) {
  var r = deg * Math.PI / 180, w = cv.width, h = cv.height;
  var W = Math.ceil(Math.abs(w * Math.cos(r)) + Math.abs(h * Math.sin(r))), H = Math.ceil(Math.abs(w * Math.sin(r)) + Math.abs(h * Math.cos(r)));
  var c = document.createElement('canvas'); c.width = W; c.height = H;
  var g = c.getContext('2d', { willReadFrequently: true });
  g.fillStyle = '#808080'; g.fillRect(0, 0, W, H);
  g.translate(W / 2, H / 2); g.rotate(r); g.drawImage(cv, -w / 2, -h / 2);
  return c;
}
/* 점이 엉뚱한 곳에 찍힌 인식 결과(눈 사이가 너무 좁거나 넓음, 확신도 낮음)는 버린다 */
function sane(f) {
  var p = f.landmarks.positions, w = f.detection.box.width;
  var ratio = Math.hypot(p[45].x - p[36].x, p[45].y - p[36].y) / w;
  var mouth = Math.hypot(p[54].x - p[48].x, p[54].y - p[48].y) / w;
  return f.detection.score >= .45 && ratio > .335 && ratio < .58 && mouth > .22 && mouth < .6;
}
async function findFaces(fa, cv) {
  var t0 = Date.now();
  var run = async function (c) {
    var tries = [[416, .45], [608, .3]];
    for (var i = 0; i < tries.length; i++) {
      var r = await fa.detectAllFaces(c, new fa.TinyFaceDetectorOptions({ inputSize: tries[i][0], scoreThreshold: tries[i][1] })).withFaceLandmarks();
      r = r.filter(sane);
      if (r.length) { r.sort(function (a, b) { return b.detection.box.area - a.detection.box.area; }); return r; }
    }
    return [];
  };
  var r = await run(cv);
  if (r.length) return { faces: r, cv: cv };
  var ex = exposed(cv), base = ex || cv;
  if (ex) { r = await run(ex); if (r.length) return { faces: r, cv: ex }; }
  var degs = [-24, 24, -45, 45];
  for (var i = 0; i < degs.length && Date.now() - t0 < 15000; i++) {
    var rc = rotated(base, degs[i]);
    r = await run(rc);
    if (r.length) return { faces: r, cv: rc };
  }
  return { faces: [], cv: cv };
}

/* ───────── 눈 기준 좌표계 ─────────
 * (a, b): 두 눈 중점이 원점, a는 눈 사이 방향, b는 아래쪽, 단위는 눈 사이 거리(iod)
 * 얼굴 크기·기울기와 상관없이 "이마는 b≈-1.2, 턱은 b≈1.9, 어깨는 b≈2.6" 처럼 같은 비율로 쓴다 */
function Frame(cv, img, eL, eR, debug) {
  var dx = eR.x - eL.x, dy = eR.y - eL.y, iod = Math.hypot(dx, dy);
  var u = [dx / iod, dy / iod], v = [-u[1], u[0]];
  var mid = [(eL.x + eR.x) / 2, (eL.y + eR.y) / 2];
  var W = cv.width, H = cv.height, D = img.data;
  var f = {
    iod: iod, mid: mid, u: u, v: v,
    P: function (a, b) { return [mid[0] + (a * u[0] + b * v[0]) * iod, mid[1] + (a * u[1] + b * v[1]) * iod]; },
    /* 사각 영역의 픽셀을 Lab 목록으로. inside = 사진 안에 들어온 비율 */
    grab: function (a0, a1, b0, b1, tag) {
      var area = (a1 - a0) * (b1 - b0) * iod * iod;
      var step = Math.max(1 / iod, Math.sqrt(area / 5000) / iod);
      var out = [], total = 0, ins = 0;
      for (var b = b0; b <= b1; b += step) for (var a = a0; a <= a1; a += step) {
        total++;
        var x = Math.round(mid[0] + (a * u[0] + b * v[0]) * iod), y = Math.round(mid[1] + (a * u[1] + b * v[1]) * iod);
        if (x < 0 || y < 0 || x >= W || y >= H) continue;
        ins++;
        var i = (y * W + x) * 4;
        out.push(rgb2lab(D[i], D[i + 1], D[i + 2]));
      }
      if (debug) debug.push({ tag: tag || '', q: [f.P(a0, b0), f.P(a1, b0), f.P(a1, b1), f.P(a0, b1)] });
      return { labs: out, inside: total ? ins / total : 0 };
    },
    gray: null,
    /* 회색조 (안경 에지 검사용) */
    g: function (x, y) {
      if (!f.gray) { f.gray = new Float32Array(W * H); for (var i = 0; i < W * H; i++) f.gray[i] = .299 * D[i * 4] + .587 * D[i * 4 + 1] + .114 * D[i * 4 + 2]; }
      x = Math.max(0, Math.min(W - 1, x)); y = Math.max(0, Math.min(H - 1, y));
      return f.gray[y * W + x];
    },
    /* 수평선(가로 테두리)이 얼마나 강한가: 세로 방향 기울기 평균 */
    hEdge: function (a0, a1, b0, b1) {
      var s = 0, n = 0, st = Math.max(1 / iod, .01);
      for (var b = b0; b <= b1; b += st) for (var a = a0; a <= a1; a += st) {
        var p = f.P(a, b), x = Math.round(p[0]), y = Math.round(p[1]);
        s += Math.abs(f.g(x, y + 2) - f.g(x, y - 2)); n++;
      }
      return n ? s / n : 0;
    }
  };
  return f;
}

/* ───────── 부위별 해석 ───────── */
function hairLike(labs, ref, th) {
  if (!labs.length || !ref) return 0;
  var n = 0; labs.forEach(function (l) { if (dE(l, ref, .6) < th) n++; });
  return n / labs.length;
}

function matchHairColor(lab, pal) {
  var q = [lab[0] * .9, lab[1], lab[2]];            // 사진 속 머리는 실제보다 밝게 찍혀서 조금 어둡게 보정
  var c = chroma(lab);
  if (c < 13) {                                      // 무채색: 검정 / 은발 / 백발
    if (lab[0] < 46) return 0;
    if (lab[0] > 80) return 6;
    return 7;
  }
  var natural = [0, 1, 2, 3, 4, 5];
  return nearest(q, pal, .8, c >= 32 ? null : natural);
}

async function analyze(file, o) {
  o = o || {};
  var OK = o.opt, gender = o.gender ? 1 : 0, debug = o.debug ? [] : null;
  var pal = {
    s: OK.s.c.map(hex2lab), hc: OK.hc.c.map(hex2lab), tc: OK.tc.c.map(hex2lab)
  };
  var cv = await toCanvas(file, 1280);

  var fa;
  try { fa = await Promise.race([init(), new Promise(function (_, no) { setTimeout(function () { no(new Error('timeout')); }, 25000); })]); }
  catch (e) { return { ok: false, code: 'lib', msg: '사진 분석 도구를 불러오지 못했어요. 인터넷 연결을 확인하고 다시 해보시거나, 아래에서 직접 꾸며주세요.' }; }

  if (o.onStep) o.onStep('analyze');
  await new Promise(function (ok) { setTimeout(ok, 40); });         // 화면에 '분석 중'이 먼저 그려지도록
  var found = await findFaces(fa, cv), faces = found.faces;
  cv = found.cv;
  if (!faces.length) return { ok: false, code: 'noface', msg: '얼굴을 찾지 못했어요. 얼굴이 정면으로 크게 나온 사진으로 다시 해보세요.' };
  var face = faces[0], pos = face.landmarks.positions;
  if (face.detection.box.width < 48) return { ok: false, code: 'small', msg: '얼굴이 너무 작게 나왔어요. 얼굴이 크게 나온 사진(상반신 정도)으로 다시 해보세요.' };

  var avg = function (i0, i1) { var x = 0, y = 0, n = i1 - i0 + 1; for (var i = i0; i <= i1; i++) { x += pos[i].x; y += pos[i].y; } return { x: x / n, y: y / n }; };
  var eL = avg(36, 41), eR = avg(42, 47);
  var img = cv.getContext('2d').getImageData(0, 0, cv.width, cv.height);
  var F = Frame(cv, img, eL, eR, debug);
  var notes = [], miss = [], patch = {};

  /* 배경색: 사진 테두리 (균일한 배경일 때만 "배경 제거"에 쓴다) */
  var bgPx = [];
  var edge = function (x0, y0, x1, y1) {
    for (var y = y0; y < y1; y += 3) for (var x = x0; x < x1; x += 3) { var i = (y * cv.width + x) * 4; bgPx.push(rgb2lab(img.data[i], img.data[i + 1], img.data[i + 2])); }
  };
  var bw = Math.max(2, Math.round(cv.width * .05)), bh = Math.max(2, Math.round(cv.height * .05));
  edge(0, 0, cv.width, bh); edge(0, 0, bw, Math.round(cv.height * .5)); edge(cv.width - bw, 0, cv.width, Math.round(cv.height * .5));
  var bgD = dominant(bgPx, 2), bgLab = bgD && bgD.lab;
  var bgSpread = bgLab ? mean(bgPx.map(function (l) { return [dE(l, bgLab), 0, 0]; }))[0] : 99;
  var bgOK = bgLab && bgSpread < 12;
  var isBg = function (l) { return bgOK && dE(l, bgLab, .8) < 9; };

  /* 1) 피부: 양쪽 뺨 + 코 아래 (눈·입·수염·앞머리를 피한 안전 구역) */
  var sk = F.grab(-.78, -.34, .3, .72, 'skin').labs.concat(F.grab(.34, .78, .3, .72, 'skin').labs, F.grab(-.2, .2, .55, .75, 'skin').labs);
  var skinLab = trimmedMean(sk, .4, .95);   // 그늘진 부분보다 빛 받은 부분이 실제 피부색에 가까움
  if (!skinLab) return { ok: false, code: 'noface', msg: '얼굴 색을 읽지 못했어요. 다른 사진으로 해보세요.' };
  /* 사진 속 피부는 조명 때문에 캐릭터 팔레트보다 훨씬 어둡게 찍혀서(보통 L 60~80 vs 팔레트 70~93) 밝기를 끌어올려 비교 */
  patch.ec = 0;                                      // 눈색은 사진에서 구분이 어려워 짙은 갈색(가장 흔한 색)으로
  patch.s = nearest([skinLab[0] + 16, skinLab[1], skinLab[2]], pal.s, .85, null, .6);
  notes.push('피부색');
  var isSkin = function (l) { return dE(l, skinLab, .55) < 17; };

  /* 2) 머리색: 이마 위 띠 (피부·배경 제거 → 남은 덩어리) */
  var top = F.grab(-.8, .8, -1.55, -1.0, 'hair');
  var cand = top.labs.filter(function (l) { return !isSkin(l); });
  var noBg = cand.filter(function (l) { return !isBg(l); });
  var hairPix = noBg.length >= 25 ? noBg : (cand.length > top.labs.length * .5 ? cand : noBg);   // 머리색 = 배경색(검은 배경)인 경우 대비
  var hairD = hairPix.length >= 25 ? dominant(hairPix, 3) : null;
  var cover = top.labs.length ? hairPix.length / top.labs.length : 0;
  var hairLab = hairD && hairD.lab;
  if (hairLab && top.inside > .4) {
    patch.hc = matchHairColor(hairLab, pal.hc);
    notes.push('머리색');
  } else miss.push('머리색');

  /* 3) 머리 모양: 이마 앞머리 / 턱선 옆 / 목 옆 에 머리색이 얼마나 있나 */
  if (hairLab && top.inside > .4) {
    var share = function (a0, a1, b0, b1, tag) {
      var g = F.grab(a0, a1, b0, b1, tag);
      if (g.inside < .5) return null;
      var px = g.labs.filter(function (l) { return !isSkin(l) && !isBg(l); });
      return hairLike(px.length ? px : [], hairLab, 22) * (px.length / g.labs.length);   // 피부가 차지한 만큼은 머리가 아님
    };
    var bangs = share(-.55, .55, -1.0, -.55, 'bangs');
    var jL = share(-1.65, -1.1, .1, 1.5, 'jawL'), jR = share(1.1, 1.65, .1, 1.5, 'jawR');
    var nL = share(-1.4, -.85, 1.95, 2.4, 'neckL'), nR = share(.85, 1.4, 1.95, 2.4, 'neckR');
    var avgOf = function (a, b) { var v = [a, b].filter(function (x) { return x != null; }); return v.length ? v.reduce(function (s, x) { return s + x; }, 0) / v.length : null; };
    var jaw = avgOf(jL, jR), neck = avgOf(nL, nR);
    if (bangs == null) bangs = 0;
    var style = null, why = '';
    if (!gender) {                                    // 여자
      if (jaw != null && jaw > .3 && neck != null && neck > .3) { style = 0; why = '긴 머리'; }
      else if (jaw != null && jaw > .3) { style = 4; why = '단발'; }
      else if (cover > .3 && jaw != null && jaw < .15 && bangs < .2) { style = 3; why = '묶은 머리'; }
      else if (cover > .3) { style = 8; why = '짧은 머리'; }
    } else {                                          // 남자
      if (jaw != null && jaw > .35 && neck != null && neck > .3) { style = 14; why = '긴 머리'; }
      else if (cover < .3) { style = 15; why = '아주 짧은 머리'; }
      else if (bangs > .45) { style = 10; why = '앞머리'; }
      else { style = 11; why = '이마를 드러낸 머리'; }
    }
    if (style != null) { patch.h = style; notes.push('머리모양(' + why + ')'); } else miss.push('머리모양');
  } else miss.push('머리모양');

  /* 4) 옷 색: 턱 아래 (목·피부·배경 제거). 사진이 턱에서 잘렸으면 건너뜀 */
  var clo = F.grab(-1.2, 1.2, 2.75, 3.9, 'top');
  if (clo.inside < .5) clo = F.grab(-1.0, 1.0, 2.45, 3.2, 'top');
  if (clo.inside >= .5) {
    var cp = clo.labs.filter(function (l) { return !isSkin(l) && !isBg(l); });
    if (cp.length >= clo.labs.length * .3 && cp.length >= 30) {
      patch.tc = nearest(dominant(cp, 3).lab, pal.tc, .9);
      notes.push('옷색');
    } else miss.push('옷색');
  } else miss.push('옷색(사진에 안 나와요)');

  /* 5) 안경 / 선글라스: 콧대 수평 에지 + 눈가 어두움 */
  var ref = Math.max(.5, F.hEdge(-.75, -.34, .3, .72) + F.hEdge(.34, .75, .3, .72));
  var bridge = F.hEdge(-.14, .14, -.28, .12);
  var eyeL = F.grab(-.55, -.12, -.2, .2, 'eyeL').labs, eyeR = F.grab(.12, .55, -.2, .2, 'eyeR').labs;
  var eyeMean = mean(eyeL.concat(eyeR));
  var dark = eyeMean && eyeMean[0] < 28 && skinLab[0] - eyeMean[0] > 32;
  var glassScore = bridge / (ref / 2 + 2);
  if (dark) { patch.it = 2; notes.push('선글라스'); }
  else if (glassScore > 2.6 && bridge > 9) { patch.it = 1; notes.push('안경'); }

  /* 6) 표정: 입꼬리 올라감 + 눈 가늘어짐 */
  var d = function (i, j) { return Math.hypot(pos[i].x - pos[j].x, pos[i].y - pos[j].y); };
  var mouthW = d(48, 54) / F.iod;
  var lift = ((pos[51].y + pos[57].y) / 2 - (pos[48].y + pos[54].y) / 2) / F.iod;
  var open = d(62, 66) / F.iod;
  var ear = ((d(37, 41) + d(38, 40)) / (2 * d(36, 39)) + (d(43, 47) + d(44, 46)) / (2 * d(42, 45))) / 2;
  var smile = mouthW > .9 && lift > .015;
  if (smile && ear < .2) { patch.ex = 2; notes.push('표정(웃는 눈)'); }
  else if (smile || open > .2) { patch.ex = 1; notes.push('표정(활짝)'); }
  else { patch.ex = 0; notes.push('표정'); }

  /* 안내: 사진 품질 */
  var warn = [];
  if (skinLab[0] < 45) warn.push('사진이 어두워서 피부색이 어둡게 나왔을 수 있어요');
  if (faces.length > 1 && faces[1].detection.box.area > face.detection.box.area * .55) warn.push('여러 명이 나와서 가장 크게 나온 얼굴로 했어요');
  if (face.detection.box.width < 70) warn.push('얼굴이 작게 나와서 정확도가 낮을 수 있어요');

  /* 얼굴 썸네일 (잘 찾았는지 눈으로 확인) */
  var th = document.createElement('canvas'); th.width = th.height = 64;
  var c0 = F.P(0, .15), side = 2.9 * F.iod;
  th.getContext('2d').drawImage(cv, c0[0] - side / 2, c0[1] - side / 2, side, side, 0, 0, 64, 64);

  var res = { ok: true, patch: patch, notes: notes, miss: miss, warn: warn, thumb: th, faces: faces.length };
  if (debug) {
    var dc = document.createElement('canvas'); dc.width = cv.width; dc.height = cv.height;
    var g = dc.getContext('2d'); g.drawImage(cv, 0, 0); g.lineWidth = 1.5;
    var col = { skin: '#0f0', hair: '#f0f', bangs: '#f80', jawL: '#0ff', jawR: '#0ff', neckL: '#ff0', neckR: '#ff0', top: '#08f', eyeL: '#f00', eyeR: '#f00' };
    debug.forEach(function (r) { g.strokeStyle = col[r.tag] || '#fff'; g.beginPath(); r.q.forEach(function (p, i) { i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]); }); g.closePath(); g.stroke(); });
    res.debugCanvas = dc;
    res.info = { eL: [eL.x, eL.y], eR: [eR.x, eR.y], cw: cv.width, ch: cv.height, iod: +F.iod.toFixed(1), skin: skinLab.map(function (x) { return +x.toFixed(1); }), hair: hairLab && hairLab.map(function (x) { return +x.toFixed(1); }), cover: +cover.toFixed(2), glassScore: +glassScore.toFixed(2), bridge: +bridge.toFixed(1), ref: +ref.toFixed(1), mouthW: +mouthW.toFixed(2), lift: +lift.toFixed(3), ear: +ear.toFixed(3), open: +open.toFixed(2), bg: bgOK };
  }
  return res;
}

window.PhotoLook = { analyze: analyze, warm: function () { init().catch(function () { }); } };
})();
