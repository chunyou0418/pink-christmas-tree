export function createFeatures(ctx) {
  const {
    THREE, scene, camera, renderer, stage, top, video, handCanvas, handCtx,
    treeGroup, treeGeo, treeCol, home, seed, rings, starGroup, starHaloMat,
    state, view, audio, glowTex, sparkTex, PARTICLE_COUNT, TREE_HEIGHT, TREE_RADIUS,
    STAR_Y, HAND_CONNECTIONS, coverTransform, rand, clamp, smoothstep, easeOutCubic,
    FaceLandmarker, ImageSegmenter, getVision, isCameraOn,
    C_WARM, C_SOFT, C_PALE, C_GOLD
  } = ctx;

  const $ = (id) => document.getElementById(id);
  const prefs = loadPrefs();
  const cam = {
    head: prefs.head !== false,
    hat: prefs.hat !== false,
    antlers: !!prefs.antlers,
    snow: prefs.snow !== false
  };

  let toastTimer = 0;
  function toast(msg) {
    const el = $('toast');
    el.textContent = msg;
    el.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('show'), 1800);
  }

  function loadPrefs() {
    try { return JSON.parse(localStorage.getItem('magic-tree-prefs') || '{}'); } catch (e) { return {}; }
  }
  function savePrefs() {
    try {
        localStorage.setItem('magic-tree-prefs', JSON.stringify({ ...cam, theme: themeIndex, uiShown }));
    } catch (e) { /* ignore */ }
  }

  /* ================= storage ================= */
  function idb() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open('magic-tree', 1);
      req.onupgradeneeded = () => req.result.createObjectStore('kv');
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }
  async function kvGet(key) {
    try {
      const db = await idb();
      return await new Promise((resolve) => {
        const tx = db.transaction('kv', 'readonly');
        const r = tx.objectStore('kv').get(key);
        r.onsuccess = () => resolve(r.result);
        r.onerror = () => resolve(undefined);
      });
    } catch (e) { return undefined; }
  }
  async function kvSet(key, val) {
    try {
      const db = await idb();
      await new Promise((resolve) => {
        const tx = db.transaction('kv', 'readwrite');
        if (val === undefined) tx.objectStore('kv').delete(key);
        else tx.objectStore('kv').put(val, key);
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
      });
    } catch (e) { /* ignore */ }
  }

  /* ================= face tracking ================= */
  let faceLandmarker = null;
  let faceLoading = null;
  let imageFace = null;
  let segmenter = null;
  let faceFrameCount = 0;
  let face = null; // smoothed normalized landmarks
  let faceSeen = 0;
  let faceAlpha = 0;
  const expr = { blinkL: 0, blinkR: 0, jaw: 0, smile: 0 };

  async function loadFace() {
    if (faceLandmarker) return faceLandmarker;
    if (faceLoading) return faceLoading;
    faceLoading = (async () => {
      const vision = await getVision();
      const options = {
        baseOptions: { modelAssetPath: './vendor/mediapipe/models/face_landmarker.task', delegate: 'GPU' },
        runningMode: 'VIDEO',
        numFaces: 1,
        minFaceDetectionConfidence: 0.35,
        minFacePresenceConfidence: 0.35,
        minTrackingConfidence: 0.35,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: false
      };
      try {
        faceLandmarker = await FaceLandmarker.createFromOptions(vision, options);
      } catch (err) {
        options.baseOptions.delegate = 'CPU';
        faceLandmarker = await FaceLandmarker.createFromOptions(vision, options);
      }
      return faceLandmarker;
    })();
    try {
      return await faceLoading;
    } catch (err) {
      faceLoading = null;
      throw err;
    }
  }

  function blendScore(list, name) {
    if (!list) return 0;
    for (const c of list) if (c.categoryName === name) return c.score;
    return 0;
  }

  function detectFace(canvas, now) {
    if (!faceLandmarker) return;
    faceFrameCount++;
    if (faceFrameCount % 2 === 1 && face) return;
    try {
      const res = faceLandmarker.detectForVideo(canvas, now);
      const lm = res.faceLandmarks && res.faceLandmarks[0];
      if (!lm) {
        faceSeen = 0;
        return;
      }
      if (!face || faceSeen === 0) {
        face = lm.map((p) => ({ x: p.x, y: p.y, z: p.z }));
      } else {
        const k = 0.55;
        for (let i = 0; i < lm.length; i++) {
          face[i].x += (lm[i].x - face[i].x) * k;
          face[i].y += (lm[i].y - face[i].y) * k;
          face[i].z += (lm[i].z - face[i].z) * k;
        }
      }
      faceSeen = performance.now();
      const bs = res.faceBlendshapes && res.faceBlendshapes[0] && res.faceBlendshapes[0].categories;
      const ease = 0.5;
      expr.blinkL += (blendScore(bs, 'eyeBlinkLeft') - expr.blinkL) * ease;
      expr.blinkR += (blendScore(bs, 'eyeBlinkRight') - expr.blinkR) * ease;
      expr.jaw += (blendScore(bs, 'jawOpen') - expr.jaw) * ease;
      const smile = (blendScore(bs, 'mouthSmileLeft') + blendScore(bs, 'mouthSmileRight')) / 2;
      expr.smile += (smile - expr.smile) * ease;
    } catch (err) {
      console.warn(err);
    }
  }

  /* ================= placeholder head ================= */
  const HEAD_W = 480;
  const HEAD_H = 640;
  const placeholder = document.createElement('canvas');
  placeholder.width = HEAD_W;
  placeholder.height = HEAD_H;
  const pctx = placeholder.getContext('2d');
  // Anchors in placeholder pixels: outer eye corners.
  const placeholderAnchor = { eyeX: 240, eyeY: 318, eyeSpan: 150 };

  function ellipse(g, x, y, rx, ry, fill) {
    g.beginPath();
    g.ellipse(x, y, rx, ry, 0, 0, Math.PI * 2);
    g.fillStyle = fill;
    g.fill();
  }

  function drawPlaceholder(blinkL, blinkR, jaw, smile) {
    const g = pctx;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, HEAD_W, HEAD_H);

    // back hair
    const hair = g.createLinearGradient(0, 60, 0, 560);
    hair.addColorStop(0, '#ffb3c8');
    hair.addColorStop(0.55, '#f27aa0');
    hair.addColorStop(1, '#c94d78');
    g.fillStyle = hair;
    g.beginPath();
    g.moveTo(240, 58);
    g.bezierCurveTo(90, 58, 62, 190, 70, 300);
    g.bezierCurveTo(62, 400, 78, 500, 120, 560);
    g.bezierCurveTo(150, 520, 170, 470, 180, 430);
    g.lineTo(300, 430);
    g.bezierCurveTo(310, 470, 330, 520, 360, 560);
    g.bezierCurveTo(402, 500, 418, 400, 410, 300);
    g.bezierCurveTo(418, 190, 390, 58, 240, 58);
    g.fill();

    // neck
    const neck = g.createLinearGradient(0, 420, 0, 560);
    neck.addColorStop(0, '#f6d2c4');
    neck.addColorStop(0.7, '#f3c8b8');
    neck.addColorStop(1, 'rgba(243,200,184,0)');
    g.fillStyle = neck;
    g.beginPath();
    g.moveTo(198, 410);
    g.lineTo(282, 410);
    g.bezierCurveTo(286, 470, 300, 500, 330, 520);
    g.lineTo(150, 520);
    g.bezierCurveTo(180, 500, 194, 470, 198, 410);
    g.closePath();
    g.fill();
    g.save();
    g.globalCompositeOperation = 'destination-out';
    const neckFade = g.createLinearGradient(0, 450, 0, 520);
    neckFade.addColorStop(0, 'rgba(0,0,0,0)');
    neckFade.addColorStop(1, 'rgba(0,0,0,1)');
    g.fillStyle = neckFade;
    g.fillRect(186, 450, 108, 80);
    g.restore();

    // ears
    ellipse(g, 128, 330, 22, 32, '#f5cfc0');
    ellipse(g, 352, 330, 22, 32, '#f5cfc0');

    // face
    const skin = g.createRadialGradient(220, 290, 20, 240, 330, 170);
    skin.addColorStop(0, '#fff0e8');
    skin.addColorStop(1, '#f6d0c2');
    g.fillStyle = skin;
    g.beginPath();
    g.moveTo(240, 170);
    g.bezierCurveTo(150, 170, 128, 250, 132, 320);
    g.bezierCurveTo(136, 400, 190, 452, 240, 462);
    g.bezierCurveTo(290, 452, 344, 400, 348, 320);
    g.bezierCurveTo(352, 250, 330, 170, 240, 170);
    g.fill();

    // blush
    ellipse(g, 168, 372, 26, 13, 'rgba(255,120,150,0.28)');
    ellipse(g, 312, 372, 26, 13, 'rgba(255,120,150,0.28)');

    // eyes
    drawEye(g, 188, 318, blinkL);
    drawEye(g, 292, 318, blinkR);

    // brows
    g.strokeStyle = '#b85a7a';
    g.lineWidth = 5;
    g.lineCap = 'round';
    g.beginPath();
    g.moveTo(160, 282); g.quadraticCurveTo(188, 272, 214, 280);
    g.moveTo(266, 280); g.quadraticCurveTo(292, 272, 320, 282);
    g.stroke();

    // nose
    g.strokeStyle = 'rgba(214,140,130,0.7)';
    g.lineWidth = 3;
    g.beginPath();
    g.moveTo(240, 350); g.quadraticCurveTo(234, 366, 242, 370);
    g.stroke();

    // mouth: a wide, sideways smile whose corners lift as the real mouth opens
    const grin = smileAmount(jaw, smile);
    const half = 18 + grin * 14;
    const lift = 2 + grin * 8;
    g.strokeStyle = '#c2455f';
    g.lineWidth = 4;
    g.lineCap = 'round';
    g.lineJoin = 'round';
    g.beginPath();
    g.moveTo(240 - half, 404 - lift);
    g.quadraticCurveTo(240, 408 + grin * 2, 240 + half, 404 - lift);
    if (grin > 0.08) {
      g.quadraticCurveTo(240, 408 + grin * 16, 240 - half, 404 - lift);
      g.closePath();
      g.fillStyle = '#e0566f';
      g.fill();
    }
    g.stroke();

    // bangs
    g.fillStyle = hair;
    g.beginPath();
    g.moveTo(118, 300);
    g.bezierCurveTo(110, 150, 170, 92, 240, 92);
    g.bezierCurveTo(310, 92, 370, 150, 362, 300);
    g.bezierCurveTo(350, 250, 330, 230, 318, 262);
    g.bezierCurveTo(300, 220, 280, 214, 268, 256);
    g.bezierCurveTo(250, 214, 232, 214, 216, 258);
    g.bezierCurveTo(200, 216, 180, 222, 164, 262);
    g.bezierCurveTo(150, 232, 130, 250, 118, 300);
    g.fill();

    // side locks
    g.beginPath();
    g.moveTo(120, 250);
    g.bezierCurveTo(100, 340, 118, 430, 150, 470);
    g.bezierCurveTo(140, 400, 146, 330, 150, 270);
    g.closePath();
    g.fill();
    g.beginPath();
    g.moveTo(360, 250);
    g.bezierCurveTo(380, 340, 362, 430, 330, 470);
    g.bezierCurveTo(340, 400, 334, 330, 330, 270);
    g.closePath();
    g.fill();

    // hair shine
    g.strokeStyle = 'rgba(255,240,246,0.55)';
    g.lineWidth = 8;
    g.beginPath();
    g.moveTo(170, 140);
    g.quadraticCurveTo(230, 112, 290, 132);
    g.stroke();

    // small star clip
    g.fillStyle = '#fbc96b';
    starPath(g, 330, 196, 16, 7);
    g.fill();
  }

  function drawEye(g, x, y, blink) {
    const b = clamp((blink - 0.15) / 0.6, 0, 1);
    const h = 22 * (1 - b);
    if (h < 3) {
      g.strokeStyle = '#5a2a3c';
      g.lineWidth = 4;
      g.beginPath();
      g.moveTo(x - 20, y + 2);
      g.quadraticCurveTo(x, y + 8, x + 20, y + 2);
      g.stroke();
      return;
    }
    ellipse(g, x, y, 21, h, '#ffffff');
    g.save();
    g.beginPath();
    g.ellipse(x, y, 21, h, 0, 0, Math.PI * 2);
    g.clip();
    const iris = g.createLinearGradient(0, y - h, 0, y + h);
    iris.addColorStop(0, '#7a3b78');
    iris.addColorStop(1, '#e07aa8');
    ellipse(g, x, y + 2, 14, Math.max(h, 6), iris);
    ellipse(g, x, y + 3, 7, Math.max(h * 0.55, 3), '#2a1424');
    ellipse(g, x - 5, y - 6, 4.5, 4.5, '#ffffff');
    ellipse(g, x + 5, y + 6, 2.2, 2.2, 'rgba(255,255,255,0.8)');
    g.restore();
    g.strokeStyle = '#4a2233';
    g.lineWidth = 4;
    g.beginPath();
    g.ellipse(x, y, 21, h, 0, Math.PI * 1.05, Math.PI * 1.95);
    g.stroke();
  }

  function starPath(g, x, y, R, r) {
    g.beginPath();
    for (let i = 0; i < 10; i++) {
      const rad = i % 2 === 0 ? R : r;
      const a = -Math.PI / 2 + (i * Math.PI) / 5;
      g.lineTo(x + Math.cos(a) * rad, y + Math.sin(a) * rad);
    }
    g.closePath();
  }

  drawPlaceholder(0, 0, 0, 0);

  let customHead = null; // { canvas, anchor }

  async function getImageFace() {
    if (imageFace) return imageFace;
    const vision = await getVision();
    imageFace = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: './vendor/mediapipe/models/face_landmarker.task', delegate: 'CPU' },
      runningMode: 'IMAGE',
      numFaces: 1
    });
    return imageFace;
  }

  async function getSegmenter() {
    if (segmenter) return segmenter;
    const vision = await getVision();
    segmenter = await ImageSegmenter.createFromOptions(vision, {
      baseOptions: { modelAssetPath: './vendor/mediapipe/models/selfie_segmenter.tflite', delegate: 'CPU' },
      runningMode: 'IMAGE',
      outputConfidenceMasks: true,
      outputCategoryMask: false
    });
    return segmenter;
  }

  function loadImage(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = src;
    });
  }

  function hasAlpha(img) {
    const c = document.createElement('canvas');
    c.width = 64; c.height = 64;
    const g = c.getContext('2d');
    g.drawImage(img, 0, 0, 64, 64);
    const d = g.getImageData(0, 0, 64, 64).data;
    let transparent = 0;
    for (let i = 3; i < d.length; i += 4) if (d[i] < 240) transparent++;
    return transparent > 40;
  }

  async function prepareHead(img) {
    const maxSide = 900;
    const k = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
    const w = Math.max(1, Math.round(img.naturalWidth * k));
    const h = Math.max(1, Math.round(img.naturalHeight * k));
    const src = document.createElement('canvas');
    src.width = w; src.height = h;
    const sg = src.getContext('2d');
    sg.drawImage(img, 0, 0, w, h);

    let lm = null;
    try {
      const fl = await getImageFace();
      const res = fl.detect(src);
      lm = res.faceLandmarks && res.faceLandmarks[0];
    } catch (err) {
      console.warn('head face detect failed', err);
    }

    let anchor;
    if (lm) {
      const a = lm[33], b = lm[263];
      anchor = {
        eyeX: ((a.x + b.x) / 2) * w,
        eyeY: ((a.y + b.y) / 2) * h,
        eyeSpan: Math.hypot((b.x - a.x) * w, (b.y - a.y) * h),
        roll: Math.atan2((b.y - a.y) * h, (b.x - a.x) * w),
        chinY: lm[152].y * h,
        topY: lm[10].y * h
      };
      if (b.x < a.x) anchor.roll = Math.atan2((a.y - b.y) * h, (a.x - b.x) * w);
    } else {
      anchor = { eyeX: w * 0.5, eyeY: h * 0.5, eyeSpan: w * 0.32, roll: 0, chinY: h * 0.72, topY: h * 0.28 };
    }

    const out = document.createElement('canvas');
    out.width = w; out.height = h;
    const og = out.getContext('2d');
    og.drawImage(src, 0, 0);

    if (!hasAlpha(img)) {
      let masked = false;
      try {
        const seg = await getSegmenter();
        const res = seg.segment(src);
        const mask = res.confidenceMasks && res.confidenceMasks[0];
        if (mask) {
          const mw = mask.width, mh = mask.height;
          const data = mask.getAsFloat32Array();
          const mc = document.createElement('canvas');
          mc.width = mw; mc.height = mh;
          const mg = mc.getContext('2d');
          const id = mg.createImageData(mw, mh);
          // Determine which confidence is the person by sampling the face center.
          const cx = clamp(Math.floor(anchor.eyeX / w * mw), 0, mw - 1);
          const cy = clamp(Math.floor(anchor.eyeY / h * mh), 0, mh - 1);
          const centerVal = data[cy * mw + cx];
          const invert = centerVal < 0.5;
          for (let i = 0; i < data.length; i++) {
            const v = invert ? 1 - data[i] : data[i];
            id.data[i * 4 + 3] = Math.round(clamp((v - 0.25) / 0.5, 0, 1) * 255);
          }
          mg.putImageData(id, 0, 0);
          og.globalCompositeOperation = 'destination-in';
          og.drawImage(mc, 0, 0, w, h);
          og.globalCompositeOperation = 'source-over';
          masked = true;
          if (res.close) res.close();
        }
      } catch (err) {
        console.warn('head segmentation failed', err);
      }
      if (!masked) {
        const fw = anchor.eyeSpan * 1.9;
        const fh = (anchor.chinY - anchor.topY) * 1.25;
        og.globalCompositeOperation = 'destination-in';
        og.beginPath();
        og.ellipse(anchor.eyeX, anchor.eyeY - fh * 0.08, fw * 0.62, fh * 0.72, anchor.roll || 0, 0, Math.PI * 2);
        og.fill();
        og.globalCompositeOperation = 'source-over';
      }
    }

    // Fade everything below the chin so shoulders do not hang over the body.
    const faceH = Math.max(20, anchor.chinY - anchor.topY);
    const fadeStart = anchor.chinY - faceH * 0.02;
    const fadeEnd = anchor.chinY + faceH * 0.22;
    const fade = og.createLinearGradient(0, fadeStart, 0, fadeEnd);
    fade.addColorStop(0, 'rgba(0,0,0,1)');
    fade.addColorStop(1, 'rgba(0,0,0,0)');
    og.globalCompositeOperation = 'destination-in';
    og.fillStyle = fade;
    og.fillRect(0, 0, w, h);
    og.globalCompositeOperation = 'source-over';

    // Limit width around the head.
    const side = anchor.eyeSpan * 2.35;
    og.globalCompositeOperation = 'destination-in';
    const sideGrad = og.createLinearGradient(anchor.eyeX - side, 0, anchor.eyeX + side, 0);
    sideGrad.addColorStop(0, 'rgba(0,0,0,0)');
    sideGrad.addColorStop(0.12, 'rgba(0,0,0,1)');
    sideGrad.addColorStop(0.88, 'rgba(0,0,0,1)');
    sideGrad.addColorStop(1, 'rgba(0,0,0,0)');
    og.fillStyle = sideGrad;
    og.fillRect(0, 0, w, h);
    og.globalCompositeOperation = 'source-over';

    const rig = detectRig(src, out, anchor, lm);
    const anim = document.createElement('canvas');
    anim.width = w;
    anim.height = h;
    return { canvas: out, source: src, anchor, rig, anim, animKey: '' };
  }

  /* ---------- uploaded head: eye and mouth rig ---------- */
  function pixelAt(data, w, h, x, y) {
    const ix = clamp(Math.round(x), 0, w - 1);
    const iy = clamp(Math.round(y), 0, h - 1);
    const i = (iy * w + ix) * 4;
    return [data[i], data[i + 1], data[i + 2], data[i + 3]];
  }

  function sampleSkin(data, w, h, cx, cy, rx, ry) {
    const samples = [];
    for (let k = 0; k < 28; k++) {
      const a = (k / 28) * Math.PI * 2;
      const p = pixelAt(data, w, h, cx + Math.cos(a) * rx * 1.35, cy + Math.sin(a) * ry * 1.35);
      if (p[3] < 180) continue;
      samples.push(p);
    }
    if (!samples.length) return [255, 236, 226];
    samples.sort((a, b) => (a[0] + a[1] + a[2]) - (b[0] + b[1] + b[2]));
    const mid = samples.slice(Math.floor(samples.length * 0.45), Math.ceil(samples.length * 0.8));
    const c = [0, 0, 0];
    for (const s of mid) { c[0] += s[0]; c[1] += s[1]; c[2] += s[2]; }
    return c.map((v) => Math.round(v / mid.length));
  }

  function sampleDark(data, w, h, cx, cy, rx, ry) {
    const samples = [];
    for (let y = -ry; y <= ry; y += Math.max(1, ry / 6)) {
      for (let x = -rx; x <= rx; x += Math.max(1, rx / 6)) {
        if ((x * x) / (rx * rx) + (y * y) / (ry * ry) > 1) continue;
        const p = pixelAt(data, w, h, cx + x, cy + y);
        if (p[3] < 180) continue;
        samples.push(p);
      }
    }
    if (!samples.length) return [70, 40, 40];
    samples.sort((a, b) => (a[0] + a[1] + a[2]) - (b[0] + b[1] + b[2]));
    const dark = samples.slice(0, Math.max(1, Math.floor(samples.length * 0.2)));
    const c = [0, 0, 0];
    for (const s of dark) { c[0] += s[0]; c[1] += s[1]; c[2] += s[2]; }
    return c.map((v) => Math.round(v / dark.length));
  }

  function measureMouthOpen(data, w, h, m, skin) {
    let interior = 0;
    let total = 0;
    for (let y = -m.ry * 0.7; y <= m.ry * 0.7; y += 1) {
      for (let x = -m.rx * 0.7; x <= m.rx * 0.7; x += 1) {
        if ((x * x) / (m.rx * m.rx * 0.5) + (y * y) / (m.ry * m.ry * 0.5) > 1) continue;
        const p = pixelAt(data, w, h, m.x + x, m.y + y);
        total++;
        const d = Math.abs(p[0] - skin[0]) + Math.abs(p[1] - skin[1]) + Math.abs(p[2] - skin[2]);
        if (d > 90) interior++;
      }
    }
    return total ? interior / total : 0;
  }

  function finalizeRig(canvas, rig) {
    const g = canvas.getContext('2d');
    const { width: w, height: h } = canvas;
    const data = g.getImageData(0, 0, w, h).data;
    for (const key of ['eyeL', 'eyeR', 'mouth']) {
      const r = rig[key];
      r.skin = sampleSkin(data, w, h, r.x, r.y, r.rx, r.ry);
      r.dark = sampleDark(data, w, h, r.x, r.y, r.rx, r.ry);
    }
    rig.mouthOpen = measureMouthOpen(data, w, h, rig.mouth, rig.mouth.skin);
    return rig;
  }

  function landmarkRig(lm, w, h) {
    const P = (i) => ({ x: lm[i].x * w, y: lm[i].y * h });
    const box = (ids, grow) => {
      const pts = ids.map(P);
      const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
      const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
      const rx = Math.max(4, (x1 - x0) / 2) * grow;
      const ry = Math.max(rx * 0.55, (y1 - y0) / 2) * grow;
      return { x: (x0 + x1) / 2, y: (y0 + y1) / 2, rx, ry };
    };
    const a = box([33, 133, 159, 145, 160, 144, 158, 153], 1.25);
    const b = box([362, 263, 386, 374, 387, 373, 385, 380], 1.25);
    const mouth = box([61, 291, 0, 17, 13, 14], 1.2);
    mouth.ry = Math.max(mouth.ry, mouth.rx * 0.45);
    return a.x <= b.x ? { eyeL: a, eyeR: b, mouth } : { eyeL: b, eyeR: a, mouth };
  }

  function heuristicRig(src, anchor) {
    const W = src.width, H = src.height;
    const sw = Math.min(260, W);
    const sh = Math.max(1, Math.round(sw * H / W));
    const c = document.createElement('canvas');
    c.width = sw; c.height = sh;
    const g = c.getContext('2d');
    g.drawImage(src, 0, 0, sw, sh);
    const d = g.getImageData(0, 0, sw, sh).data;
    const sx = W / sw, sy = H / sh;
    const N = sw * sh;

    const fallback = () => {
      const span = anchor.eyeSpan;
      const ex = anchor.eyeX, ey = anchor.eyeY;
      const fh = Math.max(span * 1.2, anchor.chinY - anchor.topY);
      return {
        eyeL: { x: ex - span * 0.32, y: ey, rx: span * 0.2, ry: span * 0.22 },
        eyeR: { x: ex + span * 0.32, y: ey, rx: span * 0.2, ry: span * 0.22 },
        mouth: { x: ex, y: ey + fh * 0.42, rx: span * 0.16, ry: span * 0.1 },
        confidence: 0
      };
    };

    const skin = new Uint8Array(N);
    const lum = new Float32Array(N);
    for (let p = 0; p < N; p++) {
      const i = p * 4;
      const r = d[i], gg = d[i + 1], b = d[i + 2], a = d[i + 3];
      lum[p] = 0.3 * r + 0.59 * gg + 0.11 * b;
      if (a < 160) continue;
      const max = Math.max(r, gg, b), min = Math.min(r, gg, b);
      if (r > 190 && gg > 150 && b > 120 && r >= gg - 4 && r - b > 6 && max - min < 100) skin[p] = 1;
    }

    // Largest skin blob is the face.
    const label = new Int32Array(N);
    let bestLabel = 0, bestN = 0, cur = 0;
    for (let p = 0; p < N; p++) {
      if (!skin[p] || label[p]) continue;
      cur++;
      let n = 0;
      const st = [p];
      label[p] = cur;
      while (st.length) {
        const q = st.pop();
        n++;
        const qx = q % sw;
        if (qx > 0 && skin[q - 1] && !label[q - 1]) { label[q - 1] = cur; st.push(q - 1); }
        if (qx < sw - 1 && skin[q + 1] && !label[q + 1]) { label[q + 1] = cur; st.push(q + 1); }
        if (q >= sw && skin[q - sw] && !label[q - sw]) { label[q - sw] = cur; st.push(q - sw); }
        if (q < N - sw && skin[q + sw] && !label[q + sw]) { label[q + sw] = cur; st.push(q + sw); }
      }
      if (n > bestN) { bestN = n; bestLabel = cur; }
    }
    if (bestN < N * 0.02) return fallback();
    let x0 = sw, y0 = sh, x1 = 0, y1 = 0;
    for (let p = 0; p < N; p++) {
      if (label[p] !== bestLabel) { skin[p] = 0; continue; }
      const x = p % sw, y = (p / sw) | 0;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
    const fw = x1 - x0 + 1, fh = y1 - y0 + 1;

    // Dark features inside the face, limited to the skin span of each row and column.
    const raw = new Uint8Array(N);
    const rowL = new Int32Array(sh).fill(-1), rowR = new Int32Array(sh).fill(-1);
    const colT = new Int32Array(sw).fill(-1), colB = new Int32Array(sw).fill(-1);
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        if (!skin[y * sw + x]) continue;
        if (rowL[y] < 0) rowL[y] = x;
        rowR[y] = x;
        if (colT[x] < 0) colT[x] = y;
        colB[x] = y;
      }
    }
    for (let y = y0; y <= y1; y++) {
      if (rowL[y] < 0) continue;
      for (let x = rowL[y] + 1; x < rowR[y]; x++) {
        const p = y * sw + x;
        if (skin[p] || d[p * 4 + 3] < 160) continue;
        if (colT[x] < 0 || y <= colT[x] || y >= colB[x]) continue;
        if (lum[p] < 150) raw[p] = 1;
      }
    }
    // Close small gaps such as eye highlights.
    const feat = new Uint8Array(N);
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        let hit = 0;
        for (let dy = -1; dy <= 1 && !hit; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const q = (y + dy) * sw + (x + dx);
            if (q >= 0 && q < N && raw[q]) { hit = 1; break; }
          }
        }
        feat[y * sw + x] = hit;
      }
    }

    const seen = new Uint8Array(N);
    const comps = [];
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const s0 = y * sw + x;
        if (!feat[s0] || seen[s0]) continue;
        const st = [s0];
        seen[s0] = 1;
        let n = 0, ax = 0, ay = 0, bx0 = x, bx1 = x, by0 = y, by1 = y;
        while (st.length) {
          const p = st.pop();
          const px = p % sw, py = (p / sw) | 0;
          n++; ax += px; ay += py;
          if (px < bx0) bx0 = px;
          if (px > bx1) bx1 = px;
          if (py < by0) by0 = py;
          if (py > by1) by1 = py;
          if (px > 0 && feat[p - 1] && !seen[p - 1]) { seen[p - 1] = 1; st.push(p - 1); }
          if (px < sw - 1 && feat[p + 1] && !seen[p + 1]) { seen[p + 1] = 1; st.push(p + 1); }
          if (p >= sw && feat[p - sw] && !seen[p - sw]) { seen[p - sw] = 1; st.push(p - sw); }
          if (p < N - sw && feat[p + sw] && !seen[p + sw]) { seen[p + sw] = 1; st.push(p + sw); }
        }
        if (n < 5) continue;
        const cw = bx1 - bx0 + 1, ch = by1 - by0 + 1;
        // Enclosure: fraction of a surrounding ring that is skin.
        let ring = 0, ringSkin = 0;
        const cx0 = (bx0 + bx1) / 2, cy0 = (by0 + by1) / 2;
        for (let k = 0; k < 24; k++) {
          const a = (k / 24) * Math.PI * 2;
          const rx0 = Math.round(cx0 + Math.cos(a) * (cw / 2 + 3));
          const ry0 = Math.round(cy0 + Math.sin(a) * (ch / 2 + 3));
          if (rx0 < 0 || ry0 < 0 || rx0 >= sw || ry0 >= sh) continue;
          ring++;
          ringSkin += skin[ry0 * sw + rx0];
        }
        comps.push({ n, x: ax / n, y: ay / n, w: cw, h: ch, enc: ring ? ringSkin / ring : 0, fill: n / (cw * ch) });
      }
    }

    const eyeCands = comps.filter((c0) =>
      c0.enc > 0.45 && c0.fill > 0.35 &&
      c0.w > fw * 0.05 && c0.w < fw * 0.32 &&
      c0.h > fh * 0.05 && c0.h < fh * 0.32 &&
      c0.w / c0.h > 0.45 && c0.w / c0.h < 2.2
    );
    let best = null;
    for (let i = 0; i < eyeCands.length; i++) {
      for (let j = i + 1; j < eyeCands.length; j++) {
        const a = eyeCands[i], b = eyeCands[j];
        const L = a.x < b.x ? a : b, R = a.x < b.x ? b : a;
        const dx = R.x - L.x;
        if (dx < fw * 0.2 || dx > fw * 0.75) continue;
        if (Math.abs(L.y - R.y) > Math.max(L.h, R.h) * 0.6) continue;
        const sizeRatio = Math.min(L.n, R.n) / Math.max(L.n, R.n);
        if (sizeRatio < 0.5) continue;
        const score = Math.sqrt(L.n * R.n) * sizeRatio * (L.enc + R.enc);
        if (!best || score > best.score) best = { L, R, score };
      }
    }
    if (!best) return fallback();

    const toEye = (c0) => ({
      x: c0.x * sx,
      y: c0.y * sy,
      rx: Math.max(c0.w * sx * 0.58, 5),
      ry: Math.max(c0.h * sy * 0.58, 5)
    });
    const eyeL = toEye(best.L);
    const eyeR = toEye(best.R);
    const eyeY = (best.L.y + best.R.y) / 2;
    const midX = (best.L.x + best.R.x) / 2;
    const gap = best.R.x - best.L.x;
    const eyeH = (best.L.h + best.R.h) / 2;

    // Prefer an enclosed blob directly below the eyes.
    let mouthBlob = null;
    for (const c0 of comps) {
      const dy = c0.y - eyeY;
      if (dy < eyeH * 0.6 || dy > gap * 0.9) continue;
      if (Math.abs(c0.x - midX) > gap * 0.28) continue;
      if (c0.enc < 0.7 || c0.w > gap * 0.6) continue;
      const score = c0.enc * Math.sqrt(c0.n) / (1 + Math.abs(c0.x - midX) * 0.15);
      if (!mouthBlob || score > mouthBlob.score) mouthBlob = { ...c0, score };
    }
    if (mouthBlob) {
      return {
        eyeL, eyeR,
        mouth: {
          x: mouthBlob.x * sx,
          y: mouthBlob.y * sy,
          rx: Math.max(mouthBlob.w * sx * 0.62, gap * sx * 0.1),
          ry: Math.max(mouthBlob.h * sy * 0.62, gap * sx * 0.06)
        },
        confidence: 0.85
      };
    }

    // Mouth: non-skin pixels in a window below the eyes.
    let mx0 = sw, mx1 = -1, my0 = sh, my1 = -1, mn = 0, max = 0, may = 0;
    const wy0 = Math.round(eyeY + eyeH * 0.7);
    const wy1 = Math.min(y1, Math.round(eyeY + gap * 0.95));
    const wx0 = Math.round(midX - gap * 0.3);
    const wx1 = Math.round(midX + gap * 0.3);
    const rows = [];
    for (let y = wy0; y <= wy1; y++) {
      let cnt = 0;
      for (let x = wx0; x <= wx1; x++) {
        const p = y * sw + x;
        if (skin[p] || d[p * 4 + 3] < 160) continue;
        const r = d[p * 4], gg = d[p * 4 + 1], b = d[p * 4 + 2];
        const reddish = r > gg + 25 && r > b + 15;
        if (lum[p] < 170 || reddish) cnt++;
      }
      rows.push({ y, cnt });
    }
    // Pick the densest contiguous band.
    let band = null;
    for (let i = 0; i < rows.length; i++) {
      if (rows[i].cnt < 2) continue;
      let j = i, sum = 0;
      while (j < rows.length && rows[j].cnt >= 2) { sum += rows[j].cnt; j++; }
      if (!band || sum > band.sum) band = { a: rows[i].y, b: rows[j - 1].y, sum };
      i = j;
    }
    let mouth;
    let conf = 0.6;
    if (band) {
      for (let y = band.a; y <= band.b; y++) {
        for (let x = wx0; x <= wx1; x++) {
          const p = y * sw + x;
          if (skin[p] || d[p * 4 + 3] < 160) continue;
          const r = d[p * 4], gg = d[p * 4 + 1], b = d[p * 4 + 2];
          if (!(lum[p] < 170 || (r > gg + 25 && r > b + 15))) continue;
          mn++; max += x; may += y;
          if (x < mx0) mx0 = x;
          if (x > mx1) mx1 = x;
          if (y < my0) my0 = y;
          if (y > my1) my1 = y;
        }
      }
    }
    if (mn >= 4) {
      mouth = {
        x: (max / mn) * sx,
        y: (may / mn) * sy,
        rx: Math.max((mx1 - mx0 + 1) * sx * 0.62, gap * sx * 0.1),
        ry: Math.max((my1 - my0 + 1) * sy * 0.62, gap * sx * 0.06)
      };
      conf = 0.85;
    } else {
      mouth = { x: midX * sx, y: (eyeY + gap * 0.55) * sy, rx: gap * sx * 0.15, ry: gap * sx * 0.08 };
    }
    return { eyeL, eyeR, mouth, confidence: conf };
  }

  function detectRig(src, out, anchor, lm) {
    const h = heuristicRig(src, anchor);
    h.source = 'image';
    if (!lm) return finalizeRig(out, h);
    const rig = finalizeRig(out, landmarkRig(lm, src.width, src.height));
    rig.confidence = 0.9;
    rig.source = 'landmark';
    const dx = rig.eyeR.x - rig.eyeL.x;
    const tilt = Math.abs(rig.eyeR.y - rig.eyeL.y) / Math.max(1, dx);
    const eyeDark = (e) => (e.skin[0] + e.skin[1] + e.skin[2]) - (e.dark[0] + e.dark[1] + e.dark[2]);
    const plausible = tilt < 0.25 && eyeDark(rig.eyeL) > 60 && eyeDark(rig.eyeR) > 60;
    const lmEye = (rig.eyeL.rx + rig.eyeR.rx) / 2;
    const hEye = (h.eyeL.rx + h.eyeR.rx) / 2;
    // Illustrated faces often get a poor human-proportioned landmark fit.
    if (h.confidence >= 0.6 && (!plausible || hEye > lmEye * 1.25)) return finalizeRig(out, h);
    if (!plausible) rig.confidence = 0.4;
    return rig;
  }

  function rgb(c, a = 1) {
    return `rgba(${c[0]},${c[1]},${c[2]},${a})`;
  }

  // Per-eye data for blinking: a mask of the eye pixels, a seamless skin fill
  // diffused in from the surrounding face, and the keyed-out upper lash line.
  function buildEyeLayers(src, eye) {
    const { x, y, rx, ry } = eye;
    const bx = Math.max(0, Math.floor(x - rx * 1.35));
    const by = Math.max(0, Math.floor(y - ry * 1.4));
    const bw = Math.min(src.width - bx, Math.ceil(rx * 2.7));
    const bh = Math.min(src.height - by, Math.ceil(ry * 2.7));
    const W = Math.max(2, bw), H = Math.max(2, bh);
    const img = src.getContext('2d').getImageData(bx, by, W, H);
    const d = img.data;
    const skin = eye.skin;
    const skinLum = 0.3 * skin[0] + 0.59 * skin[1] + 0.11 * skin[2];
    const n = W * H;

    // Eye pixels: clearly darker than skin, or a strongly different colour, inside the eye ellipse.
    const mask = new Uint8Array(n);
    for (let j = 0; j < H; j++) {
      for (let i = 0; i < W; i++) {
        const ex = (bx + i - x) / (rx * 1.12), ey = (by + j - y) / (ry * 1.18);
        if (ex * ex + ey * ey > 1) continue;
        const o = (j * W + i) * 4;
        if (d[o + 3] < 120) continue;
        const l = 0.3 * d[o] + 0.59 * d[o + 1] + 0.11 * d[o + 2];
        const diff = Math.abs(d[o] - skin[0]) + Math.abs(d[o + 1] - skin[1]) + Math.abs(d[o + 2] - skin[2]);
        if (l < skinLum - 22 || diff > 70) mask[j * W + i] = 1;
      }
    }
    // Keep only blobs that sit around the eye centre; drop hair or face outline at the edges.
    {
      const lab = new Int32Array(n);
      const blobs = [];
      for (let k0 = 0; k0 < n; k0++) {
        if (!mask[k0] || lab[k0]) continue;
        const id = blobs.length + 1;
        const st = [k0];
        lab[k0] = id;
        let cnt = 0, sxs = 0, sys = 0, edgeHits = 0;
        while (st.length) {
          const k = st.pop();
          const i = k % W, j = (k / W) | 0;
          cnt++; sxs += i; sys += j;
          const ex = (bx + i - x) / (rx * 1.12), ey = (by + j - y) / (ry * 1.18);
          if (ex * ex + ey * ey > 0.8) edgeHits++;
          if (i > 0 && mask[k - 1] && !lab[k - 1]) { lab[k - 1] = id; st.push(k - 1); }
          if (i < W - 1 && mask[k + 1] && !lab[k + 1]) { lab[k + 1] = id; st.push(k + 1); }
          if (j > 0 && mask[k - W] && !lab[k - W]) { lab[k - W] = id; st.push(k - W); }
          if (j < H - 1 && mask[k + W] && !lab[k + W]) { lab[k + W] = id; st.push(k + W); }
        }
        const cx = (bx + sxs / cnt - x) / rx, cy = (by + sys / cnt - y) / ry;
        blobs.push({ cnt, d: Math.hypot(cx, cy), edge: edgeHits / cnt });
      }
      let main = 0;
      blobs.forEach((b0, i) => {
        if (b0.d < 0.7 && (!main || b0.cnt > blobs[main - 1].cnt)) main = i + 1;
      });
      const keep = blobs.map((b0, i) => i + 1 === main || (b0.d < 0.9 && b0.edge < 0.6));
      for (let k = 0; k < n; k++) if (mask[k] && !keep[lab[k] - 1]) mask[k] = 0;
    }
    // Close holes (eye whites, highlights) by filling rows between the leftmost and rightmost eye pixel.
    for (let j = 0; j < H; j++) {
      let l0 = -1, l1 = -1;
      for (let i = 0; i < W; i++) if (mask[j * W + i]) { if (l0 < 0) l0 = i; l1 = i; }
      if (l0 >= 0 && l1 - l0 < rx * 2.2) for (let i = l0; i <= l1; i++) mask[j * W + i] = 1;
    }
    // Dilate twice so the fill also covers anti-aliased outlines.
    let cur = mask;
    for (let pass = 0; pass < 2; pass++) {
      const nx = new Uint8Array(n);
      for (let j = 0; j < H; j++) {
        for (let i = 0; i < W; i++) {
          const k = j * W + i;
          nx[k] = cur[k] || (i > 0 && cur[k - 1]) || (i < W - 1 && cur[k + 1]) || (j > 0 && cur[k - W]) || (j < H - 1 && cur[k + W]) ? 1 : 0;
        }
      }
      cur = nx;
    }
    const cover = cur;

    // Diffuse surrounding skin into the masked area.
    const R = new Float32Array(n), G = new Float32Array(n), B = new Float32Array(n);
    for (let k = 0; k < n; k++) {
      const o = k * 4;
      const l = 0.3 * d[o] + 0.59 * d[o + 1] + 0.11 * d[o + 2];
      const known = !cover[k] && d[o + 3] > 200 && l > skinLum - 40;
      R[k] = known ? d[o] : skin[0];
      G[k] = known ? d[o + 1] : skin[1];
      B[k] = known ? d[o + 2] : skin[2];
    }
    const iters = Math.ceil(Math.max(W, H) * 0.9);
    for (let it = 0; it < iters; it++) {
      for (let j = 1; j < H - 1; j++) {
        for (let i = 1; i < W - 1; i++) {
          const k = j * W + i;
          if (!cover[k]) continue;
          R[k] = (R[k - 1] + R[k + 1] + R[k - W] + R[k + W]) * 0.25;
          G[k] = (G[k - 1] + G[k + 1] + G[k - W] + G[k + W]) * 0.25;
          B[k] = (B[k - 1] + B[k + 1] + B[k - W] + B[k + W]) * 0.25;
        }
      }
    }
    const fill = document.createElement('canvas');
    fill.width = W; fill.height = H;
    const fg = fill.getContext('2d');
    const fd = fg.createImageData(W, H);
    for (let k = 0; k < n; k++) {
      const o = k * 4;
      fd.data[o] = R[k]; fd.data[o + 1] = G[k]; fd.data[o + 2] = B[k];
      fd.data[o + 3] = cover[k] ? 255 : 0;
    }
    fg.putImageData(fd, 0, 0);
    // Feather the mask edge slightly.
    const patch = document.createElement('canvas');
    patch.width = W; patch.height = H;
    const pg = patch.getContext('2d');
    pg.filter = 'blur(1px)';
    pg.drawImage(fill, 0, 0);
    pg.filter = 'none';
    pg.drawImage(fill, 0, 0);

    // Upper lash line: dark eye pixels in the top part of the eye.
    let top = H, bottom = -1, left = W, right = -1;
    for (let j = 0; j < H; j++) {
      for (let i = 0; i < W; i++) {
        if (!mask[j * W + i]) continue;
        if (j < top) top = j;
        if (j > bottom) bottom = j;
        if (i < left) left = i;
        if (i > right) right = i;
      }
    }
    if (bottom < 0) { top = Math.round(ry * 0.4); bottom = H - Math.round(ry * 0.4); left = 0; right = W - 1; }
    const eyeH = bottom - top + 1;
    const stripH = Math.max(3, Math.round(eyeH * 0.36));
    const lash = document.createElement('canvas');
    lash.width = W; lash.height = stripH;
    const lg = lash.getContext('2d');
    const ld = lg.createImageData(W, stripH);
    const edge = new Float32Array(W).fill(-1);
    for (let j = 0; j < stripH; j++) {
      for (let i = 0; i < W; i++) {
        const k = (top + j) * W + i;
        if (!mask[k]) continue;
        const o = k * 4;
        const l = 0.3 * d[o] + 0.59 * d[o + 1] + 0.11 * d[o + 2];
        const a = clamp((skinLum - l - 35) / 60, 0, 1);
        if (a <= 0) continue;
        const q = (j * W + i) * 4;
        ld.data[q] = d[o]; ld.data[q + 1] = d[o + 1]; ld.data[q + 2] = d[o + 2];
        ld.data[q + 3] = Math.round(a * 255);
        if (a > 0.5) edge[i] = j + 1;
      }
    }
    lg.putImageData(ld, 0, 0);
    // Fill gaps in the lash edge and smooth it.
    let first = -1, last = -1;
    for (let i = 0; i < W; i++) if (edge[i] >= 0) { if (first < 0) first = i; last = i; }
    if (first < 0) { first = left; last = right; for (let i = 0; i < W; i++) edge[i] = stripH * 0.7; }
    for (let i = first; i <= last; i++) {
      if (edge[i] >= 0) continue;
      let b2 = i + 1;
      while (b2 <= last && edge[b2] < 0) b2++;
      edge[i] = edge[i - 1] + (edge[b2] - edge[i - 1]) / (b2 - i + 1);
    }
    for (let i = 0; i < first; i++) edge[i] = edge[first];
    for (let i = last + 1; i < W; i++) edge[i] = edge[last];
    const smooth = new Float32Array(W);
    const sr = Math.max(2, Math.round(W * 0.05));
    for (let i = 0; i < W; i++) {
      let s2 = 0, c2 = 0;
      for (let k = -sr; k <= sr; k++) {
        const t = i + k;
        if (t < 0 || t >= W) continue;
        s2 += edge[t]; c2++;
      }
      smooth[i] = s2 / c2;
    }

    return { bx, by, W, H, patch, lash, stripH, top, eyeH, edge: smooth };
  }

  function drawBlinkingEye(g, src, eye, blink) {
    const raw = clamp((blink - 0.18) / 0.5, 0, 1);
    const b = raw * raw * (3 - 2 * raw);
    if (b < 0.02) return;
    if (!eye.layers) eye.layers = buildEyeLayers(src, eye);
    const L = eye.layers;
    // The upper lid (lash line) slides down until it rests on the bottom of the eye.
    const lidH = L.stripH * (1 - 0.35 * b);
    const k = lidH / L.stripH;
    const bottom = L.by + L.top + L.eyeH;
    const ly = L.by + L.top + (L.eyeH - lidH) * b;
    const closeTail = clamp((b - 0.8) / 0.2, 0, 1);
    const cut = (i) => {
      const e = ly + L.edge[i] * k * 0.8;
      return e + (bottom + 2 - e) * closeTail;
    };

    g.save();
    g.beginPath();
    g.moveTo(L.bx, L.by);
    g.lineTo(L.bx + L.W, L.by);
    for (let i = L.W - 1; i >= 0; i -= 2) g.lineTo(L.bx + i, cut(i));
    g.lineTo(L.bx, cut(0));
    g.closePath();
    g.clip();
    g.drawImage(L.patch, L.bx, L.by);
    g.restore();

    g.drawImage(L.lash, L.bx, ly, L.W, lidH);
  }

  // Opening the real mouth and smiling both drive the cartoon smile.
  function smileAmount(jaw, smile) {
    const fromJaw = clamp((jaw - 0.06) / 0.4, 0, 1);
    const fromSmile = clamp((smile - 0.15) / 0.45, 0, 1);
    const v = Math.max(fromJaw, fromSmile);
    return v * v * (3 - 2 * v);
  }

  function buildMouthLayers(src, mouth) {
    const { x, y, rx, ry } = mouth;
    const bx = Math.max(0, Math.floor(x - rx * 2.1));
    const by = Math.max(0, Math.floor(y - ry * 2.2));
    const W = Math.max(2, Math.min(src.width - bx, Math.ceil(rx * 4.2)));
    const H = Math.max(2, Math.min(src.height - by, Math.ceil(ry * 4.4)));
    const srcData = src.getContext('2d').getImageData(bx, by, W, H).data;
    const skin = mouth.skin;
    const n = W * H;
    const mask = new Uint8Array(n);
    for (let j = 0; j < H; j++) {
      for (let i = 0; i < W; i++) {
        const ex = (bx + i - x) / (rx * 1.15), ey = (by + j - y) / (ry * 1.2);
        if (ex * ex + ey * ey > 1) continue;
        const o = (j * W + i) * 4;
        if (srcData[o + 3] < 120) continue;
        const diff = Math.abs(srcData[o] - skin[0]) + Math.abs(srcData[o + 1] - skin[1]) + Math.abs(srcData[o + 2] - skin[2]);
        if (diff > 60) mask[j * W + i] = 1;
      }
    }
    // Fill the inside of each mouth row so light teeth and tongue stay part of the mouth.
    for (let j = 0; j < H; j++) {
      let l0 = -1, l1 = -1;
      for (let i = 0; i < W; i++) if (mask[j * W + i]) { if (l0 < 0) l0 = i; l1 = i; }
      if (l0 >= 0 && l1 - l0 < rx * 2.3) for (let i = l0; i <= l1; i++) mask[j * W + i] = 1;
    }
    const lips = new Uint8ClampedArray(n * 4);
    for (let k = 0; k < n; k++) {
      if (!mask[k]) continue;
      const o = k * 4;
      lips[o] = srcData[o]; lips[o + 1] = srcData[o + 1]; lips[o + 2] = srcData[o + 2]; lips[o + 3] = srcData[o + 3];
    }

    // Skin fill for the original mouth area.
    const fill = document.createElement('canvas');
    fill.width = W; fill.height = H;
    const fg = fill.getContext('2d');
    const fd = fg.createImageData(W, H);
    const grow = Math.max(2, Math.round(Math.min(rx, ry) * 0.25));
    for (let j = 0; j < H; j++) {
      for (let i = 0; i < W; i++) {
        const ex = (bx + i - x) / (rx * 1.15 + grow), ey = (by + j - y) / (ry * 1.2 + grow);
        const r2 = ex * ex + ey * ey;
        if (r2 > 1) continue;
        const o = (j * W + i) * 4;
        const edge = clamp((1 - Math.sqrt(r2)) / 0.25, 0, 1);
        fd.data[o] = skin[0]; fd.data[o + 1] = skin[1]; fd.data[o + 2] = skin[2];
        fd.data[o + 3] = Math.round(255 * edge);
      }
    }
    fg.putImageData(fd, 0, 0);

    // Lip colour: the darker mouth pixels, warmed so the closed smile reads as lips.
    let lr = 0, lg = 0, lb = 0, ln = 0;
    for (let k = 0; k < n; k++) {
      if (!mask[k]) continue;
      const o = k * 4;
      const l = 0.3 * srcData[o] + 0.59 * srcData[o + 1] + 0.11 * srcData[o + 2];
      if (l > 200) continue;
      lr += srcData[o]; lg += srcData[o + 1]; lb += srcData[o + 2]; ln++;
    }
    const lip = ln ? [lr / ln, lg / ln, lb / ln] : mouth.dark.slice();

    const work = document.createElement('canvas');
    work.width = W; work.height = H;
    return { bx, by, W, H, lips, fill, work, lip };
  }

  function drawMovingMouth(g, src, mouth, jaw, smile, sourceOpen) {
    const grin = smileAmount(jaw, smile);
    if (!mouth.layers) mouth.layers = buildMouthLayers(src, mouth);
    const L = mouth.layers;
    const { x, y, rx, ry } = mouth;
    const W = L.W, H = L.H;
    const wg = L.work.getContext('2d');
    const out = wg.createImageData(W, H);
    const od = out.data;
    const lips = L.lips;
    const cx = x - L.bx, cy = y - L.by;

    // Sideways open smile: wider mouth, corners lifted up and outward.
    const widen = 1 + grin * 0.7;
    const lift = ry * 0.8 * grin;
    if (grin > 0.02) {
      for (let j = 0; j < H; j++) {
        for (let i = 0; i < W; i++) {
          const dx = i - cx, dy = j - cy;
          const sxr = dx / widen;
          const u = clamp(sxr / rx, -1.2, 1.2);
          const syr = dy + lift * u * u;
          const si = Math.round(cx + sxr);
          const sj = Math.round(cy + syr);
          if (si < 0 || sj < 0 || si >= W || sj >= H) continue;
          const so = (sj * W + si) * 4;
          if (lips[so + 3] === 0) continue;
          const o = (j * W + i) * 4;
          od[o] = lips[so]; od[o + 1] = lips[so + 1]; od[o + 2] = lips[so + 2]; od[o + 3] = lips[so + 3];
        }
      }
      wg.putImageData(out, 0, 0);
    }

    g.save();
    g.drawImage(L.fill, L.bx, L.by);
    if (grin > 0.02) {
      g.globalAlpha = grin;
      g.drawImage(L.work, L.bx, L.by);
      g.globalAlpha = 1;
    }
    // Resting state: a single closed smile line.
    const rest = 1 - grin;
    if (rest > 0.02) {
      g.globalAlpha = rest;
      g.strokeStyle = rgb(L.lip.map(Math.round));
      g.lineWidth = Math.max(1.6, ry * 0.22);
      g.lineCap = 'round';
      const half = rx * 0.95;
      const corner = y - ry * 0.25;
      g.beginPath();
      g.moveTo(x - half, corner);
      g.quadraticCurveTo(x, y + ry * 0.45, x + half, corner);
      g.stroke();
      g.globalAlpha = 1;
    }
    g.restore();
  }

  function animatedCustomHead() {
    const head = customHead;
    if (!head || !head.rig) return head && head.canvas;
    const blinkL = expr.blinkL, blinkR = expr.blinkR, jaw = expr.jaw, smile = expr.smile;
    const key = [blinkL, blinkR, jaw, smile].map((v) => Math.round(v * 20)).join(',');
    if (key === head.animKey) return head.anim;
    head.animKey = key;
    const g = head.anim.getContext('2d');
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, head.anim.width, head.anim.height);
    g.drawImage(head.canvas, 0, 0);
    const rig = head.rig;
    // Detection runs on the mirrored frame, so MediaPipe's "left" is the eye on the preview's right.
    drawBlinkingEye(g, head.canvas, rig.eyeL, blinkR);
    drawBlinkingEye(g, head.canvas, rig.eyeR, blinkL);
    drawMovingMouth(g, head.canvas, rig.mouth, jaw, smile, rig.mouthOpen);
    return head.anim;
  }

  /* ---------- rig editor ---------- */
  const rigEdit = { open: false, rig: null, drag: null, view: null };

  function cloneRig(rig) {
    const c = (r) => ({ x: r.x, y: r.y, rx: r.rx, ry: r.ry });
    return { eyeL: c(rig.eyeL), eyeR: c(rig.eyeR), mouth: c(rig.mouth), confidence: rig.confidence, source: rig.source };
  }

  function openRigEditor() {
    if (!customHead) return;
    rigEdit.open = true;
    rigEdit.rig = cloneRig(customHead.rig);
    $('rig-view').classList.add('show');
    drawRigEditor();
  }

  function closeRigEditor() {
    rigEdit.open = false;
    rigEdit.drag = null;
    $('rig-view').classList.remove('show');
  }

  function drawRigEditor() {
    const cv = $('rig-canvas');
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = cv.clientWidth, ch = cv.clientHeight;
    cv.width = Math.round(cw * dpr);
    cv.height = Math.round(ch * dpr);
    const g = cv.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, cw, ch);
    const img = customHead.canvas;
    const s = Math.min(cw / img.width, ch / img.height);
    const ox = (cw - img.width * s) / 2, oy = (ch - img.height * s) / 2;
    rigEdit.view = { s, ox, oy };
    g.drawImage(img, ox, oy, img.width * s, img.height * s);
    const colors = { eyeL: '#7fd6ff', eyeR: '#7fd6ff', mouth: '#ff8fab' };
    for (const key of ['eyeL', 'eyeR', 'mouth']) {
      const r = rigEdit.rig[key];
      g.strokeStyle = colors[key];
      g.fillStyle = colors[key];
      g.lineWidth = 2;
      g.beginPath();
      g.ellipse(ox + r.x * s, oy + r.y * s, r.rx * s, r.ry * s, 0, 0, Math.PI * 2);
      g.stroke();
      g.beginPath();
      g.arc(ox + (r.x + r.rx) * s, oy + r.y * s, 5, 0, Math.PI * 2);
      g.fill();
    }
  }

  function rigPoint(e) {
    const cv = $('rig-canvas');
    const rect = cv.getBoundingClientRect();
    const v = rigEdit.view;
    return { x: (e.clientX - rect.left - v.ox) / v.s, y: (e.clientY - rect.top - v.oy) / v.s };
  }

  $('rig-canvas').addEventListener('pointerdown', (e) => {
    if (!rigEdit.rig) return;
    const p = rigPoint(e);
    const s = rigEdit.view.s;
    for (const key of ['mouth', 'eyeL', 'eyeR']) {
      const r = rigEdit.rig[key];
      if (Math.hypot(p.x - (r.x + r.rx), p.y - r.y) * s < 10) {
        rigEdit.drag = { key, mode: 'size' };
        break;
      }
      const inside = ((p.x - r.x) / r.rx) ** 2 + ((p.y - r.y) / r.ry) ** 2 <= 1.3;
      if (inside) {
        rigEdit.drag = { key, mode: 'move', dx: r.x - p.x, dy: r.y - p.y };
        break;
      }
    }
    if (rigEdit.drag) e.currentTarget.setPointerCapture(e.pointerId);
  });
  $('rig-canvas').addEventListener('pointermove', (e) => {
    if (!rigEdit.drag) return;
    const p = rigPoint(e);
    const r = rigEdit.rig[rigEdit.drag.key];
    if (rigEdit.drag.mode === 'move') {
      r.x = p.x + rigEdit.drag.dx;
      r.y = p.y + rigEdit.drag.dy;
    } else {
      const ratio = r.ry / Math.max(1, r.rx);
      r.rx = Math.max(3, Math.abs(p.x - r.x));
      r.ry = Math.max(3, r.rx * ratio);
    }
    drawRigEditor();
  });
  const endRigDrag = () => { rigEdit.drag = null; };
  $('rig-canvas').addEventListener('pointerup', endRigDrag);
  $('rig-canvas').addEventListener('pointercancel', endRigDrag);
  $('rig-canvas').addEventListener('wheel', (e) => {
    if (!rigEdit.rig) return;
    const p = rigPoint(e);
    for (const key of ['mouth', 'eyeL', 'eyeR']) {
      const r = rigEdit.rig[key];
      if (((p.x - r.x) / r.rx) ** 2 + ((p.y - r.y) / r.ry) ** 2 <= 1.3) {
        e.preventDefault();
        const k = Math.exp(-e.deltaY * 0.002);
        r.rx = Math.max(3, r.rx * k);
        r.ry = Math.max(3, r.ry * k);
        drawRigEditor();
        break;
      }
    }
  }, { passive: false });
  $('rig-auto').addEventListener('click', () => {
    const fresh = detectRig(customHead.source, customHead.canvas, customHead.anchor, null);
    rigEdit.rig = cloneRig(fresh);
    drawRigEditor();
  });
  $('rig-cancel').addEventListener('click', closeRigEditor);
  $('rig-save').addEventListener('click', async () => {
    customHead.rig = finalizeRig(customHead.canvas, cloneRig(rigEdit.rig));
    customHead.animKey = '';
    await kvSet('headRig', serializeRig(customHead));
    closeRigEditor();
    toast('五官位置已保存');
  });

  function serializeRig(head) {
    const w = head.canvas.width, h = head.canvas.height;
    const n = (r) => ({ x: r.x / w, y: r.y / h, rx: r.rx / w, ry: r.ry / h });
    return { eyeL: n(head.rig.eyeL), eyeR: n(head.rig.eyeR), mouth: n(head.rig.mouth) };
  }

  function restoreRig(head, saved) {
    if (!saved || !saved.eyeL || !saved.eyeR || !saved.mouth) return;
    const w = head.canvas.width, h = head.canvas.height;
    const d = (r) => ({ x: r.x * w, y: r.y * h, rx: r.rx * w, ry: r.ry * h });
    head.rig = finalizeRig(head.canvas, { eyeL: d(saved.eyeL), eyeR: d(saved.eyeR), mouth: d(saved.mouth), confidence: 1, source: 'manual' });
    head.animKey = '';
  }

  async function setCustomHead(blob, persist) {
    const url = URL.createObjectURL(blob);
    try {
      const img = await loadImage(url);
      customHead = await prepareHead(img);
      if (persist) {
        await kvSet('headRig', undefined);
      } else {
        restoreRig(customHead, await kvGet('headRig'));
      }
      cam.head = true;
      syncCamButtons();
      if (persist) await kvSet('head', blob);
      toast('形象已换上');
      if (persist && customHead.rig.confidence < 0.7) {
        openRigEditor();
      }
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  kvGet('head').then((blob) => {
    if (blob) setCustomHead(blob, false).catch((e) => console.warn(e));
  });

  /* ================= accessories ================= */
  function drawHat(g, fw) {
    // local frame: origin at eye midpoint, +x right, +y down, fw = face width
    const baseY = -fw * 0.62;
    g.save();
    g.translate(0, baseY);
    g.rotate(-0.12);
    const red = g.createLinearGradient(0, -fw * 0.9, 0, 0);
    red.addColorStop(0, '#ff4d6a');
    red.addColorStop(1, '#c81e3c');
    g.fillStyle = red;
    g.beginPath();
    g.moveTo(-fw * 0.52, 0);
    g.bezierCurveTo(-fw * 0.45, -fw * 0.55, -fw * 0.05, -fw * 0.95, fw * 0.35, -fw * 0.82);
    g.bezierCurveTo(fw * 0.55, -fw * 0.72, fw * 0.62, -fw * 0.45, fw * 0.52, -fw * 0.28);
    g.bezierCurveTo(fw * 0.4, -fw * 0.42, fw * 0.3, -fw * 0.3, fw * 0.5, 0);
    g.closePath();
    g.fill();
    g.fillStyle = 'rgba(255,255,255,0.18)';
    g.beginPath();
    g.moveTo(-fw * 0.3, -fw * 0.08);
    g.quadraticCurveTo(-fw * 0.2, -fw * 0.5, fw * 0.1, -fw * 0.7);
    g.quadraticCurveTo(-fw * 0.05, -fw * 0.4, -fw * 0.05, -fw * 0.08);
    g.fill();
    // brim
    g.fillStyle = '#fff6f8';
    roundRect(g, -fw * 0.6, -fw * 0.1, fw * 1.2, fw * 0.22, fw * 0.11);
    g.fill();
    g.fillStyle = 'rgba(220,200,210,0.6)';
    roundRect(g, -fw * 0.56, fw * 0.04, fw * 1.12, fw * 0.06, fw * 0.03);
    g.fill();
    // pom
    ellipse(g, fw * 0.55, -fw * 0.26, fw * 0.13, fw * 0.13, '#fff6f8');
    g.restore();
  }

  // Highest opaque point of the cartoon head above the eye line, in head-image pixels.
  function cartoonCrown(head) {
    if (head.crown !== undefined) return head.crown;
    const c = head.canvas;
    const a = head.anchor;
    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    const x0 = Math.max(0, Math.floor(a.eyeX - a.eyeSpan * 0.9));
    const x1 = Math.min(c.width - 1, Math.ceil(a.eyeX + a.eyeSpan * 0.9));
    let crown = a.topY !== undefined ? a.topY : 0;
    outer: for (let y = 0; y < c.height; y++) {
      let n = 0;
      for (let x = x0; x <= x1; x += 2) if (d[(y * c.width + x) * 4 + 3] > 140) n++;
      if (n > (x1 - x0) * 0.12) { crown = y; break outer; }
    }
    // If the picture is cut off at the top, estimate the crown from the face proportions.
    const faceH = Math.max(a.eyeSpan, (a.chinY !== undefined ? a.chinY : a.eyeY + a.eyeSpan * 0.8) - a.eyeY);
    crown = Math.max(crown, a.eyeY - faceH * 1.35);
    head.crown = crown;
    return crown;
  }

  function drawAntlers(g, fw, baseOverride) {
    const baseY = baseOverride !== undefined ? baseOverride : -fw * 0.55;
    g.save();
    g.lineCap = 'round';
    g.lineJoin = 'round';
    g.strokeStyle = '#8a5a3c';
    g.lineWidth = fw * 0.07;
    for (const s of [-1, 1]) {
      g.beginPath();
      g.moveTo(s * fw * 0.28, baseY + fw * 0.08);
      g.quadraticCurveTo(s * fw * 0.42, baseY - fw * 0.25, s * fw * 0.55, baseY - fw * 0.55);
      g.moveTo(s * fw * 0.4, baseY - fw * 0.18);
      g.lineTo(s * fw * 0.22, baseY - fw * 0.38);
      g.moveTo(s * fw * 0.48, baseY - fw * 0.36);
      g.lineTo(s * fw * 0.68, baseY - fw * 0.4);
      g.stroke();
    }
    g.strokeStyle = 'rgba(255,220,190,0.35)';
    g.lineWidth = fw * 0.02;
    for (const s of [-1, 1]) {
      g.beginPath();
      g.moveTo(s * fw * 0.3, baseY);
      g.quadraticCurveTo(s * fw * 0.42, baseY - fw * 0.25, s * fw * 0.53, baseY - fw * 0.5);
      g.stroke();
    }
    // ears
    g.fillStyle = '#a8704c';
    for (const s of [-1, 1]) {
      g.beginPath();
      g.ellipse(s * fw * 0.55, baseY + fw * 0.12, fw * 0.16, fw * 0.08, s * 0.4, 0, Math.PI * 2);
      g.fill();
      g.fillStyle = '#f2b8a0';
      g.beginPath();
      g.ellipse(s * fw * 0.56, baseY + fw * 0.12, fw * 0.09, fw * 0.04, s * 0.4, 0, Math.PI * 2);
      g.fill();
      g.fillStyle = '#a8704c';
    }
    g.restore();
  }

  function roundRect(g, x, y, w, h, r) {
    g.beginPath();
    g.moveTo(x + r, y);
    g.arcTo(x + w, y, x + w, y + h, r);
    g.arcTo(x + w, y + h, x, y + h, r);
    g.arcTo(x, y + h, x, y, r);
    g.arcTo(x, y, x + w, y, r);
    g.closePath();
  }

  /* ================= camera snow ================= */
  const camFlakes = [];
  for (let i = 0; i < 70; i++) {
    camFlakes.push({ x: Math.random(), y: Math.random(), r: rand(0.8, 2.6), v: rand(0.04, 0.12), p: rand(0, 6.28) });
  }
  let camGust = 0;
  let lastOverlay = performance.now();

  /* ================= fingertip trails ================= */
  const trails = [[], []];
  const trailSparks = [];

  function mapper() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = handCanvas.width;
    const h = handCanvas.height;
    const tr = coverTransform(video.videoWidth || 16, video.videoHeight || 9, w / dpr, h / dpr);
    return {
      dpr, w, h,
      map: (p) => ({
        x: (p.x * (video.videoWidth || 16) * tr.scale + tr.ox) * dpr,
        y: (p.y * (video.videoHeight || 9) * tr.scale + tr.oy) * dpr
      })
    };
  }

  function drawOverlay(result) {
    const now = performance.now();
    const dt = Math.min(0.05, (now - lastOverlay) / 1000);
    lastOverlay = now;
    const g = handCtx;
    const M = mapper();
    const { dpr, w, h, map } = M;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, w, h);
    if (!isCameraOn()) return;

    // warm lens tint and vignette
    const tint = g.createRadialGradient(w / 2, h * 0.45, h * 0.2, w / 2, h * 0.5, Math.max(w, h) * 0.7);
    tint.addColorStop(0, 'rgba(255,170,190,0.06)');
    tint.addColorStop(1, 'rgba(40,8,24,0.38)');
    g.fillStyle = tint;
    g.fillRect(0, 0, w, h);

    const faceAlive = face && faceSeen && now - faceSeen < 400;
    faceAlpha += ((faceAlive ? 1 : 0) - faceAlpha) * Math.min(1, dt * 8);
    const hint = $('cam-hint');
    if (faceLandmarker && (cam.head || cam.hat || cam.antlers) && !faceAlive) {
      hint.textContent = '未检测到人脸，请面向摄像头';
      hint.classList.add('show');
    } else {
      hint.classList.remove('show');
    }

    if (face && faceAlpha > 0.02) {
      const e1 = map(face[33]);
      const e2 = map(face[263]);
      const left = e1.x <= e2.x ? e1 : e2;
      const right = e1.x <= e2.x ? e2 : e1;
      const mid = { x: (left.x + right.x) / 2, y: (left.y + right.y) / 2 };
      const roll = Math.atan2(right.y - left.y, right.x - left.x);
      const span = Math.hypot(right.x - left.x, right.y - left.y);
      const c1 = map(face[234]);
      const c2 = map(face[454]);
      const fw = Math.hypot(c2.x - c1.x, c2.y - c1.y);
      const nose = map(face[1]);
      // yaw proxy from nose offset along the eye axis
      const ax = Math.cos(roll), ay = Math.sin(roll);
      const yaw = clamp(((nose.x - mid.x) * ax + (nose.y - mid.y) * ay) / Math.max(1, fw) * 2.2, -0.8, 0.8);
      const yawScale = Math.cos(yaw * 0.7);

      g.save();
      g.globalAlpha = faceAlpha;
      g.translate(mid.x, mid.y);
      g.rotate(roll);

      if (cam.antlers && !cam.head) drawAntlers(g, fw);

      let crownY = -fw * 0.55;
      let crownW = fw;
      if (cam.head) {
        g.save();
        g.translate(yaw * fw * 0.12, 0);
        if (customHead) {
          const a = customHead.anchor;
          const s = (span / Math.max(1, a.eyeSpan)) * 1.08;
          g.scale(s * yawScale, s);
          g.rotate(-(a.roll || 0));
          g.drawImage(animatedCustomHead(), -a.eyeX, -a.eyeY);
          crownY = (cartoonCrown(customHead) - a.eyeY) * s;
          crownW = Math.max(fw, a.eyeSpan * s * 1.55);
        } else {
          drawPlaceholder(expr.blinkL, expr.blinkR, expr.jaw, expr.smile);
          const a = placeholderAnchor;
          const s = (span / a.eyeSpan) * 1.22;
          g.scale(s * yawScale, s);
          g.drawImage(placeholder, -a.eyeX, -a.eyeY);
          crownY = (70 - a.eyeY) * s;
          crownW = Math.max(fw, 300 * s);
        }
        g.restore();
      }
      if (cam.hat) drawHat(g, fw);
      if (cam.antlers && cam.head) {
        // Sit the antlers on top of the cartoon head so the head cannot cover them.
        g.save();
        g.translate(yaw * fw * 0.12, 0);
        const antlerW = Math.min(crownW, fw * 1.15);
        // Root the antlers in the upper hair of the cartoon head.
        let base = crownY * 0.55;
        if (cam.hat) base = Math.min(base, -fw * 0.7);
        drawAntlers(g, antlerW, base);
        g.restore();
      }
      g.restore();
    }

    // lens snow
    if (cam.snow || camGust > 0.02) {
      const strength = cam.snow ? 1 : camGust;
      g.fillStyle = 'rgba(255,248,252,0.85)';
      for (const f of camFlakes) {
        f.y += f.v * dt * (1 + camGust * 2.5);
        f.x += Math.sin(now / 900 + f.p) * 0.01 * dt + camGust * 0.08 * dt;
        if (f.y > 1.03) { f.y = -0.03; f.x = Math.random(); }
        if (f.x > 1.03) f.x = -0.03;
        g.globalAlpha = 0.75 * strength;
        g.beginPath();
        g.arc(f.x * w, f.y * h, f.r * dpr, 0, Math.PI * 2);
        g.fill();
      }
      g.globalAlpha = 1;
    }

    drawSoftHands(g, result, map, dpr, dt);
    if (circle.pts.length > 2 && (circle.active && now - circle.active < 400 || Math.abs(circle.signed) > 0.15)) {
      g.save();
      g.globalCompositeOperation = 'lighter';
      g.lineCap = 'round';
      g.lineJoin = 'round';
      const pts = circle.pts.map(map);
      for (let i = 1; i < pts.length; i++) {
        const u = i / pts.length;
        g.strokeStyle = `rgba(255, 214, 140, ${0.15 + 0.7 * u})`;
        g.lineWidth = (2 + 5 * u) * dpr;
        g.beginPath();
        g.moveTo(pts[i - 1].x, pts[i - 1].y);
        g.lineTo(pts[i].x, pts[i].y);
        g.stroke();
      }
      g.restore();
    }
    if (overlayFlash > 0.01) {
      const cx = w / 2, cy = h / 2;
      const rr = Math.hypot(w, h) * (0.15 + (1 - overlayFlash) * 0.6);
      g.save();
      g.globalCompositeOperation = 'lighter';
      const col = overlayKind === 'explode' ? '255,107,144' : overlayKind === 'firework' ? '255,224,138' : '255,190,210';
      const grd = g.createRadialGradient(cx, cy, 0, cx, cy, rr);
      grd.addColorStop(0, `rgba(${col},0)`);
      grd.addColorStop(0.8, `rgba(${col},${0.35 * overlayFlash})`);
      grd.addColorStop(1, `rgba(${col},0)`);
      g.fillStyle = grd;
      g.fillRect(0, 0, w, h);
      g.restore();
    }
  }

  function drawSoftHands(g, result, map, dpr, dt) {
    const hands = (result && result.landmarks) || [];
    const mapped = hands.map((lm) => lm.map(map));
    const used = new Set();
    const assigned = mapped.map(() => -1);
    // Follow each hand by position, so a left/right label swap cannot bridge the two hands.
    const pairs = [];
    mapped.forEach((pts, i) => {
      trails.forEach((trail, t) => {
        const last = trail[trail.length - 1];
        if (!last) return;
        const wrist = pts[0];
        pairs.push({ i, t, d: Math.hypot(wrist.x - last.wx, wrist.y - last.wy) });
      });
    });
    pairs.sort((a, b) => a.d - b.d);
    for (const pair of pairs) {
      if (assigned[pair.i] >= 0 || used.has(pair.t)) continue;
      const pts = mapped[pair.i];
      const palm = Math.hypot(pts[0].x - pts[9].x, pts[0].y - pts[9].y);
      if (pair.d > Math.max(48 * dpr, palm * 1.4)) continue;
      assigned[pair.i] = pair.t;
      used.add(pair.t);
    }
    mapped.forEach((pts, i) => {
      if (assigned[i] >= 0) return;
      const free = trails.findIndex((_, t) => !used.has(t));
      if (free < 0) return;
      trails[free].length = 0;
      assigned[i] = free;
      used.add(free);
    });
    g.save();
    g.globalCompositeOperation = 'lighter';
    for (let i = 0; i < mapped.length; i++) {
      if (assigned[i] < 0) continue;
      const pts = mapped[i];
      const trail = trails[assigned[i]];
      const tip = pts[8];
      const last = trail[trail.length - 1];
      const palmLen = Math.hypot(pts[0].x - pts[9].x, pts[0].y - pts[9].y);
      if (last && Math.hypot(tip.x - last.x, tip.y - last.y) > Math.max(36 * dpr, palmLen * 1.1)) {
        trail.length = 0;
      }
      trail.push({ x: tip.x, y: tip.y, wx: pts[0].x, wy: pts[0].y, t: performance.now() });
      if (trail.length > 18) trail.shift();
      if (trail.length > 1) {
        const prev = trail[trail.length - 2];
        const sp = Math.hypot(tip.x - prev.x, tip.y - prev.y);
        if (sp > 2 * dpr && trailSparks.length < 160) {
          trailSparks.push({
            x: tip.x + rand(-3, 3) * dpr, y: tip.y + rand(-3, 3) * dpr,
            vx: rand(-20, 20) * dpr, vy: rand(-10, 30) * dpr,
            life: 0, max: rand(0.35, 0.7), r: rand(1.2, 2.6) * dpr
          });
        }
      }

      // faint bones
      g.strokeStyle = 'rgba(255,190,210,0.28)';
      g.lineWidth = 1.6 * dpr;
      g.beginPath();
      for (const [a, b] of HAND_CONNECTIONS) {
        g.moveTo(pts[a].x, pts[a].y);
        g.lineTo(pts[b].x, pts[b].y);
      }
      g.stroke();

      // palm glow
      const palm = { x: (pts[0].x + pts[9].x) / 2, y: (pts[0].y + pts[9].y) / 2 };
      const pr = Math.max(10 * dpr, Math.hypot(pts[0].x - pts[9].x, pts[0].y - pts[9].y) * 0.7);
      softDot(g, palm.x, palm.y, pr, '255,140,170', 0.35);

      for (const j of [4, 8, 12, 16, 20]) {
        softDot(g, pts[j].x, pts[j].y, (j === 8 || j === 4 ? 9 : 6) * dpr, j === 8 ? '255,236,200' : '255,200,215', 0.9);
      }
      for (const j of [0, 5, 9, 13, 17]) {
        softDot(g, pts[j].x, pts[j].y, 4 * dpr, '255,180,200', 0.55);
      }

      // trail ribbon
      for (let k = 1; k < trail.length; k++) {
        const a = k / trail.length;
        g.strokeStyle = `rgba(255,150,180,${0.5 * a})`;
        g.lineWidth = (1 + 5 * a) * dpr;
        g.lineCap = 'round';
        g.beginPath();
        g.moveTo(trail[k - 1].x, trail[k - 1].y);
        g.lineTo(trail[k].x, trail[k].y);
        g.stroke();
      }
    }
    trails.forEach((trail, t) => {
      if (!used.has(t) && trail.length) trail.length = 0;
    });
    for (let i = trailSparks.length - 1; i >= 0; i--) {
      const s = trailSparks[i];
      s.life += dt;
      if (s.life >= s.max) { trailSparks.splice(i, 1); continue; }
      s.x += s.vx * dt;
      s.y += s.vy * dt;
      const a = 1 - s.life / s.max;
      softDot(g, s.x, s.y, s.r * 2.2, '255,220,230', a);
    }
    g.restore();
  }

  function softDot(g, x, y, r, rgb, a) {
    const grd = g.createRadialGradient(x, y, 0, x, y, r);
    grd.addColorStop(0, `rgba(${rgb},${a})`);
    grd.addColorStop(0.4, `rgba(${rgb},${a * 0.45})`);
    grd.addColorStop(1, `rgba(${rgb},0)`);
    g.fillStyle = grd;
    g.beginPath();
    g.arc(x, y, r, 0, Math.PI * 2);
    g.fill();
  }

  /* ================= view control ================= */
  let pinchPrev = null;
  let zoomPrev = null;
  let dragging = null;

  const circle = { pts: [], angle: 0, active: 0, travel: 0, signed: 0, zoomBase: 1, zooming: false, seen: 0 };
  let spinVel = 0;
  let spinEnergy = 0;
  let spinZoom = 0;

  function circleProgress() {
    if (circle.zooming) return 1;
    return clamp(Math.abs(circle.signed) / 0.55, 0, 1);
  }

  function gestureControl() {}

  stage.addEventListener('pointerdown', (e) => {
    if (state.phase === 'idle') return;
    if (e.target.closest('button, aside, input')) return;
    dragging = { x: e.clientX, y: e.clientY, moved: 0 };
    stage.setPointerCapture && stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const dx = e.clientX - dragging.x;
    const dy = e.clientY - dragging.y;
    dragging.x = e.clientX;
    dragging.y = e.clientY;
    dragging.moved += Math.abs(dx) + Math.abs(dy);
    view.yaw -= dx * 0.008;
    view.pitch = clamp(view.pitch + dy * 0.012, -2.5, 4);
  });
  const endDrag = (e) => {
    dragging = null;
  };
  stage.addEventListener('pointerup', endDrag);
  stage.addEventListener('pointercancel', () => { dragging = null; });
  stage.addEventListener('wheel', (e) => {
    if (state.phase === 'idle') return;
    e.preventDefault();
    view.zoom = clamp(view.zoom * Math.exp(-e.deltaY * 0.0012), 0.7, 1.7);
  }, { passive: false });

  // touch pinch zoom on stage
  const touches = new Map();
  let touchZoom = null;
  stage.addEventListener('pointerdown', (e) => {
    if (e.pointerType !== 'touch' || state.phase === 'idle') return;
    touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (touches.size === 2) {
      const [a, b] = [...touches.values()];
      touchZoom = { d: Math.hypot(a.x - b.x, a.y - b.y), zoom: view.zoom };
      dragging = null;
    }
  });
  stage.addEventListener('pointermove', (e) => {
    if (!touches.has(e.pointerId)) return;
    touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (touchZoom && touches.size === 2) {
      const [a, b] = [...touches.values()];
      view.zoom = clamp(touchZoom.zoom * (Math.hypot(a.x - b.x, a.y - b.y) / Math.max(1, touchZoom.d)), 0.7, 1.7);
    }
  });
  const clearTouch = (e) => {
    touches.delete(e.pointerId);
    if (touches.size < 2) touchZoom = null;
  };
  stage.addEventListener('pointerup', clearTouch);
  stage.addEventListener('pointercancel', clearTouch);

  function updateView(dt) {
    view.spin = 0;
    view.bob = 0;
  }

  /* ================= heart morph ================= */
  const heartPos = new Float32Array(PARTICLE_COUNT * 3);
  for (let i = 0; i < PARTICLE_COUNT; i++) {
    const t = rand(0, Math.PI * 2);
    const fill = Math.sqrt(Math.random());
    const hx = 16 * Math.pow(Math.sin(t), 3);
    const hy = 13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t);
    const s = 0.17;
    heartPos[i * 3] = hx * s * fill;
    heartPos[i * 3 + 1] = 3.4 + hy * s * fill;
    heartPos[i * 3 + 2] = rand(-0.35, 0.35) * (1 - fill * 0.5);
  }
  let heartOn = false;
  let heartAmt = 0;
  let heartHold = 0;

  function setHeart(on) {
    const allowed = state.phase === 'tree' || state.phase === 'growing' || state.phase === 'reforming';
    if (on && allowed) {
      heartHold++;
      if (heartHold >= 6 && !heartOn) {
        heartOn = true;
        toast('爱心圣诞树');
        audio.chimes();
      }
    } else {
      heartHold = 0;
      if (heartOn && !on) heartOn = false;
    }
    if (!allowed) heartOn = false;
  }

  function morphTree(pos, dt, time) {
    heartAmt += ((heartOn ? 1 : 0) - heartAmt) * Math.min(1, dt * 3.2);
    if (heartAmt < 0.002) return;
    const e = heartAmt * heartAmt * (3 - 2 * heartAmt);
    const beat = 1 + Math.max(0, Math.sin(time * 5)) * 0.04;
    for (let i = 0; i < PARTICLE_COUNT; i++) {
      const j = i * 3;
      const hx = heartPos[j] * beat;
      const hy = 3.4 + (heartPos[j + 1] - 3.4) * beat;
      pos[j] += (hx - pos[j]) * e;
      pos[j + 1] += (hy - pos[j + 1]) * e;
      pos[j + 2] += (heartPos[j + 2] - pos[j + 2]) * e;
    }
  }

  /* ================= decorations ================= */
  const deco = new THREE.Group();
  treeGroup.add(deco);

  // light string
  const LIGHTS = 96;
  const lightPos = new Float32Array(LIGHTS * 3);
  const lightCol = new Float32Array(LIGHTS * 3);
  const lightSeed = [];
  const lightHome = [];
  const lightScatter = [];
  function scatterTarget(x, y, z) {
    const dir = new THREE.Vector3(rand(-1, 1), rand(-0.7, 0.85), rand(-0.8, 0.35)).normalize();
    const d = rand(8, 15);
    return [dir.x * d, 3.2 + dir.y * d * 0.85, dir.z * d * 0.7];
  }
  const lightPalette = [
    new THREE.Color('#ffe08a'), new THREE.Color('#ff7aa0'), new THREE.Color('#9fe3ff'),
    new THREE.Color('#c8ffb0'), new THREE.Color('#ffffff')
  ];
  for (let i = 0; i < LIGHTS; i++) {
    const yn = 0.04 + (i / LIGHTS) * 0.9;
    const r = TREE_RADIUS * (1 - yn) + 0.12;
    const a = yn * 6.5 * Math.PI * 2;
    lightPos[i * 3] = Math.cos(a) * r;
    lightPos[i * 3 + 1] = yn * TREE_HEIGHT;
    lightPos[i * 3 + 2] = Math.sin(a) * r;
    lightSeed.push(rand(0, 6.28));
    lightHome.push([lightPos[i * 3], lightPos[i * 3 + 1], lightPos[i * 3 + 2]]);
    lightScatter.push(scatterTarget());
  }
  const lightGeo = new THREE.BufferGeometry();
  lightGeo.setAttribute('position', new THREE.BufferAttribute(lightPos, 3));
  lightGeo.setAttribute('color', new THREE.BufferAttribute(lightCol, 3));
  const lightMat = new THREE.PointsMaterial({
    size: 0.22, map: sparkTex, vertexColors: true, transparent: true, opacity: 0,
    depthWrite: false, blending: THREE.AdditiveBlending, sizeAttenuation: true
  });
  const lights = new THREE.Points(lightGeo, lightMat);
  lights.frustumCulled = false;
  deco.add(lights);

  // crystal ornaments
  const ORN = 34;
  const ornGeo = new THREE.IcosahedronGeometry(1, 2);
  const ornMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0 });
  const ornaments = new THREE.InstancedMesh(ornGeo, ornMat, ORN);
  const ornGlowPos = new Float32Array(ORN * 3);
  const ornGlowCol = new Float32Array(ORN * 3);
  const ornData = [];
  const m4 = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const v3 = new THREE.Vector3();
  const sc = new THREE.Vector3();
  for (let i = 0; i < ORN; i++) {
    const yn = 0.08 + ((i + rand(0, 0.6)) / ORN) * 0.8;
    const r = TREE_RADIUS * (1 - yn) * 0.98 + 0.08;
    const a = i * 2.39996 + rand(-0.2, 0.2);
    const size = rand(0.07, 0.12) * (1.15 - yn * 0.4);
    const far = scatterTarget();
    ornData.push({ x: Math.cos(a) * r, y: yn * TREE_HEIGHT, z: Math.sin(a) * r, sx: far[0], sy: far[1], sz: far[2], size, c: i % lightPalette.length, p: rand(0, 6) });
  }
  const ornGlowGeo = new THREE.BufferGeometry();
  ornGlowGeo.setAttribute('position', new THREE.BufferAttribute(ornGlowPos, 3));
  ornGlowGeo.setAttribute('color', new THREE.BufferAttribute(ornGlowCol, 3));
  const ornGlowMat = new THREE.PointsMaterial({
    size: 0.42, map: glowTex, vertexColors: true, transparent: true, opacity: 0,
    depthWrite: false, blending: THREE.AdditiveBlending
  });
  const ornGlow = new THREE.Points(ornGlowGeo, ornGlowMat);
  ornGlow.frustumCulled = false;
  deco.add(ornaments, ornGlow);
  const tmpColor = new THREE.Color();
  ornData.forEach((o, i) => {
    v3.set(o.x, o.y, o.z);
    sc.setScalar(o.size);
    m4.compose(v3, q, sc);
    ornaments.setMatrixAt(i, m4);
    ornaments.setColorAt(i, lightPalette[o.c]);
    ornGlowPos[i * 3] = o.x;
    ornGlowPos[i * 3 + 1] = o.y;
    ornGlowPos[i * 3 + 2] = o.z;
  });

  // aurora
  const auroraMat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uOpacity: { value: 0 },
      uA: { value: new THREE.Color('#ff6b90') },
      uB: { value: new THREE.Color('#8f7bff') }
    },
    vertexShader: `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: `
      uniform float uTime;
      uniform float uOpacity;
      uniform vec3 uA;
      uniform vec3 uB;
      varying vec2 vUv;
      void main() {
        float x = vUv.x;
        float wave = sin(x * 6.0 + uTime * 0.25) * 0.08 + sin(x * 13.0 - uTime * 0.4) * 0.03;
        float band = smoothstep(0.0, 0.5, vUv.y) * (1.0 - smoothstep(0.55 + wave, 1.0, vUv.y));
        float curtain = 0.55 + 0.45 * sin(x * 22.0 + sin(x * 5.0 + uTime * 0.3) * 2.0 + uTime * 0.2);
        float edge = smoothstep(0.0, 0.2, x) * smoothstep(1.0, 0.8, x);
        vec3 col = mix(uA, uB, vUv.y + wave * 2.0);
        float a = band * curtain * edge * uOpacity;
        gl_FragColor = vec4(col * a, a);
      }`,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide
  });
  const aurora = new THREE.Mesh(new THREE.PlaneGeometry(46, 16, 1, 1), auroraMat);
  aurora.position.set(0, 9.5, -20);
  scene.add(aurora);

  kvSet('photos', undefined);

  /* ================= gifts ================= */
  const gifts = new THREE.Group();
  scene.add(gifts);
  let giftsOn = false;
  let giftAmt = 0;
  const giftBoxes = [];
  const giftColors = [0xff6b90, 0xfbc96b, 0x9fe3ff, 0xc8a2ff, 0xff9fb5];
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2 + 0.3;
    const r = 2.35 + (i % 2) * 0.35;
    const s = rand(0.32, 0.5);
    const box = new THREE.Group();
    const body = new THREE.Mesh(
      new THREE.BoxGeometry(s, s * 0.85, s),
      new THREE.MeshBasicMaterial({ color: giftColors[i % giftColors.length], transparent: true })
    );
    body.position.y = s * 0.425;
    const ribbonMat = new THREE.MeshBasicMaterial({ color: i % 2 ? 0xfff3f8 : 0xffe08a, transparent: true });
    const r1 = new THREE.Mesh(new THREE.BoxGeometry(s * 1.02, s * 0.87, s * 0.16), ribbonMat);
    const r2 = new THREE.Mesh(new THREE.BoxGeometry(s * 0.16, s * 0.87, s * 1.02), ribbonMat);
    r1.position.y = r2.position.y = s * 0.425;
    const bow = new THREE.Mesh(new THREE.TorusGeometry(s * 0.14, s * 0.04, 8, 16), ribbonMat);
    bow.position.y = s * 0.92;
    bow.rotation.x = Math.PI / 2;
    box.add(body, r1, r2, bow);
    box.position.set(Math.cos(a) * r, 0, Math.sin(a) * r);
    box.rotation.y = -a + rand(-0.4, 0.4);
    box.userData.mats = [body.material, ribbonMat];
    gifts.add(box);
    giftBoxes.push(box);
  }
  gifts.visible = false;

  function toggleGifts() {
    if (state.phase === 'idle') {
      toast('先用单指点亮圣诞树');
      return;
    }
    giftsOn = !giftsOn;
    if ($('gift-btn')) $('gift-btn').classList.toggle('on', giftsOn);
    toast(giftsOn ? '礼物送到啦' : '礼物收起来了');
    if (giftsOn) audio.chimes();
  }

  /* ================= sleigh ================= */
  const sleighCanvas = document.createElement('canvas');
  sleighCanvas.width = 512;
  sleighCanvas.height = 256;
  const sleighTex = new THREE.CanvasTexture(sleighCanvas);
  sleighTex.colorSpace = THREE.SRGBColorSpace;
  function makeSleighTexture(gallop = 0) {
    const c = sleighCanvas;
    const g = c.getContext('2d');
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, c.width, c.height);
    g.lineCap = 'round';
    g.lineJoin = 'round';
    // reindeer: each deer has its own leap, so the pair runs out of step
    const deer = (x, y0, phase) => {
      const stride = gallop + phase;
      const s = Math.sin(stride);
      const cyc = Math.cos(stride);
      const leap = 0.5 + 0.5 * s;
      const y = y0 - leap * 12;
      const surge = cyc * 3;
      const stretch = 1 + 0.06 * s;
      x += surge;
      g.save();
      g.translate(x, y);
      g.rotate(cyc * 0.12);
      g.scale(stretch, 1 - 0.04 * s);
      g.translate(-x, -y);
      // far legs, darker
      const leg = (lx, ly, upper, lower, color, width) => {
        const kx = lx + Math.sin(upper) * 14;
        const ky = ly + Math.cos(upper) * 14;
        const fx = kx + Math.sin(lower) * 13;
        const fy = ky + Math.cos(lower) * 13;
        g.strokeStyle = color;
        g.lineWidth = width;
        g.beginPath();
        g.moveTo(lx, ly);
        g.lineTo(kx, ky);
        g.lineTo(fx, fy);
        g.stroke();
        g.fillStyle = '#6e432c';
        g.beginPath(); g.ellipse(fx, fy, 4.2, 2.6, lower, 0, Math.PI * 2); g.fill();
      };
      const front = Math.sin(stride);
      const hind = Math.sin(stride + 0.85);
      leg(x - 14, y + 4, -0.2 - hind * 0.55, -0.35 - hind * 0.5 + cyc * 0.15, '#8d5a38', 5.5);
      leg(x + 12, y + 4, 0.25 + front * 0.55, 0.1 + front * 0.4 - cyc * 0.22, '#8d5a38', 5.5);
      leg(x - 18, y + 5, -0.3 - Math.sin(stride + 1.25) * 0.58, -0.25 - Math.sin(stride + 0.4) * 0.5, '#b8764c', 6.5);
      leg(x + 16, y + 3, 0.15 + Math.sin(stride + 0.45) * 0.6, 0.3 + Math.sin(stride + 1.1) * 0.48, '#b8764c', 6.5);
      g.fillStyle = '#c98a5e';
      g.beginPath(); g.ellipse(x, y, 27, 13, 0, 0, Math.PI * 2); g.fill();
      g.beginPath(); g.ellipse(x - 26, y - 4 - s * 1.2, 7, 5, -0.4 + s * 0.15, 0, Math.PI * 2); g.fill();
      const nod = cyc * 1.0;
      g.strokeStyle = '#c98a5e';
      g.lineWidth = 7;
      g.beginPath();
      g.moveTo(x + 16, y - 4); g.lineTo(x + 24, y - 16 + nod);
      g.stroke();
      g.fillStyle = '#c98a5e';
      g.beginPath(); g.ellipse(x + 28, y - 18 + nod, 11, 9, -0.25 + cyc * 0.03, 0, Math.PI * 2); g.fill();
      // keep the antlers steadier than the body so they only sway a little
      g.save();
      g.translate(x + 26, y - 26 + nod);
      g.rotate(-cyc * 0.09);
      g.scale(1 / stretch, 1);
      g.translate(-(x + 26), -(y - 26 + nod));
      g.strokeStyle = '#f3d2b0';
      g.lineWidth = 3.2;
      g.beginPath();
      g.moveTo(x + 26, y - 26 + nod); g.lineTo(x + 22, y - 42 + nod); g.lineTo(x + 14, y - 48 + nod);
      g.moveTo(x + 22, y - 36 + nod); g.lineTo(x + 32, y - 44 + nod);
      g.stroke();
      g.restore();
      g.fillStyle = '#ff4d6a';
      g.beginPath(); g.arc(x + 38, y - 16 + nod, 3.6, 0, Math.PI * 2); g.fill();
      g.restore();
      return { x: x + 20, y: y - 8 + nod * 0.4 };
    };
    const back = deer(318, 128, 0);
    const front = deer(412, 112, Math.PI * 0.92);
    // reins follow the leaping deer
    g.strokeStyle = 'rgba(255,230,180,0.8)';
    g.lineWidth = 2.4;
    g.beginPath();
    g.moveTo(232, 122 - (0.5 + 0.5 * Math.sin(gallop + 0.6)) * 3);
    g.quadraticCurveTo((232 + back.x) * 0.5, Math.max(back.y, 122) + 8, back.x, back.y);
    g.quadraticCurveTo((back.x + front.x) * 0.5, Math.max(back.y, front.y) + 8, front.x, front.y);
    g.stroke();
    // sleigh lags the deer by a little, and rocks on the same stride
    const rock = Math.sin(gallop + 0.6);
    g.save();
    g.translate(0, 28 - (0.5 + 0.5 * rock) * 3);
    g.translate(170, 110);
    g.rotate(Math.cos(gallop + 0.6) * 0.03);
    g.translate(-170, -110);
    g.fillStyle = '#e23b55';
    g.beginPath();
    g.moveTo(110, 90);
    g.lineTo(230, 90);
    g.quadraticCurveTo(250, 90, 246, 120);
    g.lineTo(120, 128);
    g.quadraticCurveTo(100, 120, 110, 90);
    g.fill();
    g.fillStyle = '#fbc96b';
    g.fillRect(112, 104, 132, 6);
    g.strokeStyle = '#fbc96b';
    g.lineWidth = 4;
    g.beginPath();
    g.moveTo(100, 142); g.lineTo(240, 142); g.quadraticCurveTo(262, 140, 256, 122);
    g.moveTo(130, 128); g.lineTo(130, 142);
    g.moveTo(220, 124); g.lineTo(220, 142);
    g.stroke();
    // santa
    const santaBob = Math.sin(gallop + 1.4) * 1.2;
    g.fillStyle = '#d42a45';
    g.beginPath(); g.arc(170, 72 + santaBob, 18, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#ffe0d0';
    g.beginPath(); g.arc(176, 50 + santaBob, 10, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#fff';
    g.beginPath(); g.arc(176, 58 + santaBob, 9, 0, Math.PI); g.fill();
    g.fillStyle = '#d42a45';
    g.beginPath(); g.moveTo(166, 44 + santaBob); g.lineTo(186, 44 + santaBob); g.lineTo(170, 28 + santaBob); g.fill();
    // sack
    g.fillStyle = '#8a5a3c';
    g.beginPath(); g.ellipse(130, 78 + santaBob * 0.6, 18, 16, 0, 0, Math.PI * 2); g.fill();
    g.restore();
    sleighTex.needsUpdate = true;
    return sleighTex;
  }
  const sleighMat = new THREE.SpriteMaterial({ map: makeSleighTexture(), transparent: true, opacity: 0, depthWrite: false });
  const sleigh = new THREE.Sprite(sleighMat);
  sleigh.scale.set(8.4, 4.2, 1);
  sleigh.visible = false;
  scene.add(sleigh);
  let sleighT = -1;
  const sleighTrail = [];
  const SLEIGH_TRAIL = 120;
  const stPos = new Float32Array(SLEIGH_TRAIL * 3);
  const stGeo = new THREE.BufferGeometry();
  stGeo.setAttribute('position', new THREE.BufferAttribute(stPos, 3));
  const stMat = new THREE.PointsMaterial({
    size: 0.16, map: sparkTex, color: 0xffe08a, transparent: true, opacity: 0.9,
    depthWrite: false, blending: THREE.AdditiveBlending
  });
  const stPoints = new THREE.Points(stGeo, stMat);
  stPoints.frustumCulled = false;
  stGeo.setDrawRange(0, 0);
  scene.add(stPoints);

  function launchSleigh() {
    if (sleighT >= 0) return;
    magic('sleigh');
    sleighT = 0;
    sleigh.visible = true;
    audio.chimes();
  }

  /* ================= themes ================= */
  const baseCol = Float32Array.from(treeCol);
  const ringBase = rings.map((r) => Float32Array.from(r.geometry.attributes.color.array));
  const THEMES = [
    { name: '粉色星河', auroraA: '#ff6b90', auroraB: '#8f7bff', halo: [1.0, 0.72, 0.32] },
    { name: '午夜金', auroraA: '#3d6bff', auroraB: '#fbc96b', halo: [1.0, 0.78, 0.35] },
    { name: '冰雪蓝', auroraA: '#5fd0ff', auroraB: '#b8a8ff', halo: [0.6, 0.85, 1.0] }
  ];
  let themeIndex = clamp(prefs.theme | 0, 0, THEMES.length - 1);

  function recolor(src, dst, idx) {
    for (let i = 0; i < src.length; i += 3) {
      const r = src[i], g = src[i + 1], b = src[i + 2];
      const lum = 0.3 * r + 0.59 * g + 0.11 * b;
      const gold = clamp((g - b) * 2.2, 0, 1);
      if (idx === 0) {
        dst[i] = r; dst[i + 1] = g; dst[i + 2] = b;
      } else if (idx === 1) {
        // deep blue body, keep gold accents
        const br = 0.18 * lum + 0.05, bg = 0.32 * lum + 0.08, bb = 0.95 * lum + 0.12;
        dst[i] = br + (1.0 * lum + 0.1 - br) * gold;
        dst[i + 1] = bg + (0.78 * lum + 0.05 - bg) * gold;
        dst[i + 2] = bb + (0.35 * lum - bb) * gold;
      } else {
        const ir = 0.35 * lum + 0.08, ig = 0.78 * lum + 0.1, ib = 1.0 * lum + 0.12;
        dst[i] = ir + (0.9 - ir) * gold * 0.5;
        dst[i + 1] = ig + (0.95 - ig) * gold * 0.5;
        dst[i + 2] = ib;
      }
    }
  }

  function applyTheme(idx, announce) {
    themeIndex = idx;
    recolor(baseCol, treeCol, idx);
    treeGeo.attributes.color.needsUpdate = true;
    rings.forEach((r, i) => {
      recolor(ringBase[i], r.geometry.attributes.color.array, idx);
      r.geometry.attributes.color.needsUpdate = true;
      const trail = r.userData.trail;
      if (trail) {
        const cols = idx === 0 ? [0xfbc96b, 0xff9fb5] : idx === 1 ? [0xfbc96b, 0x4f7dff] : [0xbfe9ff, 0x7fd6ff];
        trail.material.color.setHex(cols[i % 2]);
      }
    });
    const t = THEMES[idx];
    auroraMat.uniforms.uA.value.set(t.auroraA);
    auroraMat.uniforms.uB.value.set(t.auroraB);
    starHaloMat.color.setRGB(t.halo[0], t.halo[1], t.halo[2]);
    $('theme-btn').textContent = '主题 · ' + t.name;
    if (announce) toast('主题切换为' + t.name);
    savePrefs();
  }

  /* ================= capture ================= */
  function composeShot() {
    const out = document.createElement('canvas');
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = Math.round(window.innerWidth * dpr);
    const H = Math.round(window.innerHeight * dpr);
    out.width = W; out.height = H;
    const g = out.getContext('2d');
    g.fillStyle = '#030305';
    g.fillRect(0, 0, W, H);
    const topH = Math.round(top.clientHeight * dpr);
    if (isCameraOn() && video.videoWidth) {
      const tr = coverTransform(video.videoWidth, video.videoHeight, W, topH);
      g.save();
      g.beginPath(); g.rect(0, 0, W, topH); g.clip();
      g.translate(W, 0);
      g.scale(-1, 1);
      g.drawImage(video, tr.ox, tr.oy, tr.dw, tr.dh);
      g.restore();
      g.drawImage(handCanvas, 0, 0, W, topH);
    }
    ctx.composer.render();
    g.drawImage(renderer.domElement, 0, topH, W, H - topH);
    g.fillStyle = 'rgba(255,232,240,0.85)';
    g.font = `${Math.round(16 * dpr)}px "PingFang SC", sans-serif`;
    g.textAlign = 'right';
    g.fillText('粉色星河圣诞树', W - 16 * dpr, H - 16 * dpr);
    return out;
  }

  function download(blob, name) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }

  function stamp() {
    const d = new Date();
    const p = (n) => String(n).padStart(2, '0');
    return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
  }

  function screenshot() {
    const c = composeShot();
    c.toBlob((blob) => {
      if (!blob) return;
      download(blob, `圣诞树-${stamp()}.png`);
      toast('截图已保存');
    }, 'image/png');
  }

  function afterRender() {}

  /* ================= UI wiring ================= */
  function syncCamButtons() {
    document.querySelectorAll('[data-cam]').forEach((b) => b.classList.toggle('on', !!cam[b.dataset.cam]));
    $('head-reset-btn').style.display = customHead ? '' : 'none';
    $('head-rig-btn').style.display = customHead ? '' : 'none';
  }
  $('head-rig-btn').addEventListener('click', openRigEditor);
  document.querySelectorAll('[data-cam]').forEach((b) => {
    b.addEventListener('click', () => {
      const k = b.dataset.cam;
      cam[k] = !cam[k];
      syncCamButtons();
      savePrefs();
    });
  });
  $('head-upload-btn').addEventListener('click', () => $('head-file').click());
  $('head-file').addEventListener('change', async (e) => {
    const f = e.target.files && e.target.files[0];
    e.target.value = '';
    if (!f) return;
    toast('正在处理形象…');
    try {
      await setCustomHead(f, true);
      savePrefs();
    } catch (err) {
      console.warn(err);
      toast('形象处理失败，请换一张图片');
    }
  });
  $('head-reset-btn').addEventListener('click', async () => {
    customHead = null;
    await kvSet('head', undefined);
    await kvSet('headRig', undefined);
    syncCamButtons();
    toast('已恢复默认形象');
  });
  $('theme-btn').addEventListener('click', () => applyTheme((themeIndex + 1) % THEMES.length, true));
  $('sleigh-btn').addEventListener('click', launchSleigh);
  $('shot-btn').addEventListener('click', screenshot);
  let uiShown = true;
  $('guide-toggle').addEventListener('click', () => {
    const el = $('guide');
    el.classList.toggle('collapsed');
    $('guide-toggle').textContent = el.classList.contains('collapsed') ? '展开' : '收起';
  });
  if (window.innerWidth < 640) {
    $('guide').classList.add('collapsed');
    $('guide-toggle').textContent = '展开';
  }
  syncCamButtons();
  applyTheme(themeIndex, false);

  function onCameraStart() {
    $('cam-tools').classList.add('show');
    loadFace().catch((err) => {
      console.warn('Face model failed to load', err);
      toast('人脸模型加载失败');
    });
  }

  /* ================= per-frame ================= */
  let decoAmt = 0;
  let decoSpread = 0;
  let lightBoost = 0;
  let snowGust = 0;
  let gustCool = 0;
  const api = {
    get snowGust() { return snowGust; },
    detectFace, drawOverlay, gestureControl, updateView, setHeart, morphTree,
    toggleGifts, launchSleigh, onCameraStart, afterRender,
    // debug
    debugFace(lm) {
      face = lm.map((p) => ({ x: p.x, y: p.y, z: 0 }));
      faceSeen = performance.now() + 1e9;
    },
    cam,
    magic,
    circleProgress,
    expr,
    getCustomHead: () => customHead,
    renderCustom: () => animatedCustomHead(),
    openRigEditor,
    faceStatus: () => ({ loaded: !!faceLandmarker, seen: faceSeen, frames: faceFrameCount, alpha: faceAlpha }),
    applyTheme,
    screenshot,
    setHeartImmediate(on) { heartOn = on; }
  };

  /* ---------- magic feedback ---------- */
  const waves = [];
  const waveGeo = new THREE.RingGeometry(0.92, 1, 96);
  function spawnWave(y, color, speed, maxR) {
    const mat = new THREE.MeshBasicMaterial({
      color, transparent: true, opacity: 0.9, side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending, depthWrite: false
    });
    const mesh = new THREE.Mesh(waveGeo, mat);
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.y = y;
    scene.add(mesh);
    waves.push({ mesh, t: 0, speed, maxR });
  }
  const spinRibbon = [];
  const RIBBON = 180;
  const ribPos = new Float32Array(RIBBON * 3);
  const ribGeo = new THREE.BufferGeometry();
  ribGeo.setAttribute('position', new THREE.BufferAttribute(ribPos, 3));
  const ribMat = new THREE.PointsMaterial({
    size: 0.2, map: sparkTex, color: 0xffc1d2, transparent: true, opacity: 0,
    depthWrite: false, blending: THREE.AdditiveBlending
  });
  const ribbon = new THREE.Points(ribGeo, ribMat);
  ribbon.frustumCulled = false;
  treeGroup.add(ribbon);
  for (let i = 0; i < RIBBON; i++) spinRibbon.push({ a: (i / RIBBON) * Math.PI * 2, y: (i % 30) / 30 * TREE_HEIGHT, r: TREE_RADIUS * (1 - (i % 30) / 30) + 0.3 });

  let overlayFlash = 0;
  let overlayKind = '';
  const spellText = {
    draw: '✨ 圣诞树现身',
    snap: '🫰 响指 · 点亮圣诞树',
    light: '🫰 响指 · 点亮圣诞树',
    explode: '🎆 星海炸开',
    reform: '🌀 星光重聚',
    firework: '🎆 烟花升空',
    sleigh: '🦌 驯鹿来了',
    spin: '🌀 星河旋转',
    snow: '❄️ 飘雪'
  };
  let spellTimer = 0;
  function spell(kind) {
    const el = $('spell');
    if (!el) return;
    el.textContent = '';
    el.classList.remove('show');
    clearTimeout(spellTimer);
  }
  function magic(kind) {
    overlayFlash = 1;
    overlayKind = kind;
    spell(kind);
    if (kind === 'draw') spawnWave(0.05, 0xff9fb5, 5, 6);
    if (kind === 'snap') spawnWave(0.1, 0xffe08a, 7, 5);
    if (kind === 'light') {
      for (let i = 0; i < 3; i++) spawnWave(0.2 + i * 0.1, i % 2 ? 0xffe08a : 0xff9fb5, 4 + i, 7);
    }
    if (kind === 'explode') {
      spawnWave(2.5, 0xff6b90, 9, 9);
      spawnWave(3.5, 0xffe08a, 7, 8);
    }
    if (kind === 'reform') spawnWave(0.1, 0xffc1d2, 6, 6);
    if (kind === 'firework') spawnWave(0.1, 0xffe08a, 8, 7);
    if (kind === 'sleigh') spawnWave(STAR_Y, 0xffe08a, 5, 6);
  }
  function updateMagic(dt) {
    for (let i = waves.length - 1; i >= 0; i--) {
      const w = waves[i];
      w.t += dt;
      const r = 0.4 + w.t * w.speed;
      w.mesh.scale.setScalar(r);
      w.mesh.material.opacity = Math.max(0, 0.9 * (1 - r / w.maxR));
      if (r >= w.maxR) {
        scene.remove(w.mesh);
        w.mesh.material.dispose();
        waves.splice(i, 1);
      }
    }
    overlayFlash = Math.max(0, overlayFlash - dt * 1.6);
    const e = spinEnergy;
    ribMat.opacity = e * 0.95;
    ribbon.visible = e > 0.02;
    if (ribbon.visible) {
      for (let i = 0; i < RIBBON; i++) {
        const s = spinRibbon[i];
        const a = s.a + performance.now() / 900;
        ribPos[i * 3] = Math.cos(a) * s.r * 1.15;
        ribPos[i * 3 + 1] = s.y;
        ribPos[i * 3 + 2] = Math.sin(a) * s.r * 1.15;
      }
      ribGeo.attributes.position.needsUpdate = true;
    }
  }

  api.update = function update(dt, time) {
    const visible = state.phase === 'idle' ? 0 : state.treeOpacity;
    const scattering = state.phase === 'exploding' || state.phase === 'sea';
    const growReveal = state.phase === 'growing' ? clamp((state.phaseTime - 0.55) / 3.6, 0, 1) : 1;
    const decoTarget = visible * (1 - heartAmt);
    decoAmt += (decoTarget - decoAmt) * Math.min(1, dt * 3);
    deco.rotation.y = 0;
    const spreadTarget = scattering ? 1 : 0;
    decoSpread += (spreadTarget - decoSpread) * Math.min(1, dt * (scattering ? 1.8 : 8));
    if (state.phase === 'growing' || state.phase === 'idle') decoSpread = 0;
    const spread = decoSpread * decoSpread * (3 - 2 * decoSpread);
    if (heartAmt > 0.5) starGroup.visible = false;
    deco.visible = decoAmt > 0.01;

    const faceAlive = face && faceSeen && performance.now() - faceSeen < 400;
    lightBoost = 0;
    snowGust = 0;
    camGust = 0;

    const litFront = state.lit ? -0.8 + easeOutCubic(clamp((state.litTime - 0.25) / 1.6, 0, 1)) * (TREE_HEIGHT + 2.2) : -1;
    lightMat.opacity = decoAmt;
    for (let i = 0; i < LIGHTS; i++) {
      const tw = 0.55 + 0.45 * Math.sin(time * 3.2 + lightSeed[i] * 3);
      const on = state.lit ? 1 - smoothstep(litFront - 0.6, litFront, lightHome[i][1]) : 0;
      const appear = state.phase === 'growing' ? clamp((growReveal * 1.3 - lightHome[i][1] / TREE_HEIGHT) * 4, 0, 1) : 1;
      const k = (0.55 + tw * 0.6) * (1 + lightBoost * 0.9) * (0.08 + 0.92 * on) * appear;
      tmpColor.copy(lightPalette[i % lightPalette.length]).multiplyScalar(k);
      lightCol[i * 3] = tmpColor.r;
      lightCol[i * 3 + 1] = tmpColor.g;
      lightCol[i * 3 + 2] = tmpColor.b;
      const s = lightScatter[i];
      const home = lightHome[i];
      lightPos[i * 3] = home[0] + (s[0] - home[0]) * spread;
      lightPos[i * 3 + 1] = home[1] + (s[1] - home[1]) * spread;
      lightPos[i * 3 + 2] = home[2] + (s[2] - home[2]) * spread;
    }
    lightGeo.attributes.color.needsUpdate = true;
    lightGeo.attributes.position.needsUpdate = true;

    const litAll = state.lit ? clamp((state.litTime - 0.25) / 1.4, 0, 1) : 0;
    ornMat.opacity = decoAmt * (0.45 + 0.5 * litAll);
    ornGlowMat.opacity = decoAmt * (0.16 + (0.39 + lightBoost * 0.3) * litAll);
    updateMagic(dt, time);
    ornData.forEach((o, i) => {
      const appear = state.phase === 'growing' ? clamp((growReveal * 1.3 - o.y / TREE_HEIGHT) * 4, 0, 1) : 1;
      const k = (0.6 + 0.4 * Math.sin(time * 2 + o.p)) * appear;
      tmpColor.copy(lightPalette[o.c]).multiplyScalar(k);
      ornGlowCol[i * 3] = tmpColor.r;
      ornGlowCol[i * 3 + 1] = tmpColor.g;
      ornGlowCol[i * 3 + 2] = tmpColor.b;
      const x = o.x + (o.sx - o.x) * spread;
      const y = o.y + (o.sy - o.y) * spread;
      const z = o.z + (o.sz - o.z) * spread;
      v3.set(x, y, z);
      sc.setScalar(o.size * appear);
      m4.compose(v3, q, sc);
      ornaments.setMatrixAt(i, m4);
      ornGlowPos[i * 3] = x;
      ornGlowPos[i * 3 + 1] = y;
      ornGlowPos[i * 3 + 2] = z;
    });
    ornaments.instanceMatrix.needsUpdate = true;
    ornGlowGeo.attributes.position.needsUpdate = true;
    ornGlowGeo.attributes.color.needsUpdate = true;

    auroraMat.uniforms.uTime.value = time;
    const aurTarget = state.phase === 'idle' ? 0.12 : 0.32;
    auroraMat.uniforms.uOpacity.value += (aurTarget - auroraMat.uniforms.uOpacity.value) * Math.min(1, dt * 1.5);
    aurora.rotation.y = Math.sin(time * 0.05) * 0.15;

    giftAmt += ((giftsOn && state.phase !== 'idle' ? 1 : 0) - giftAmt) * Math.min(1, dt * 3);
    gifts.visible = giftAmt > 0.01;
    giftBoxes.forEach((b, i) => {
      const s = giftAmt;
      b.scale.setScalar(Math.max(0.001, s));
      b.position.y = (1 - s) * 0.6 + Math.abs(Math.sin(time * 2 + i)) * 0.03 * s;
      for (const m of b.userData.mats) m.opacity = s;
    });

    if (sleighT >= 0) {
      sleighT += dt;
      const dur = 7;
      const u = sleighT / dur;
      const x = -20 + u * 40;
      const y = STAR_Y + 0.35 + Math.sin(u * Math.PI) * 1.1 + Math.sin(time * 9) * 0.12;
      sleigh.position.set(x, y, -4);
      sleighMat.rotation = Math.sin(time * 9) * 0.03;
      makeSleighTexture(time * 11);
      sleighMat.opacity = smoothstep(0, 0.08, u) * (1 - smoothstep(0.9, 1, u));
      sleighTrail.push({ x: x - 3.2, y: y - 0.6, z: -6, life: 0 });
      if (u >= 1) {
        sleighT = -1;
        sleigh.visible = false;
      }
    }
    let n = 0;
    for (let i = sleighTrail.length - 1; i >= 0; i--) {
      const p = sleighTrail[i];
      p.life += dt;
      if (p.life > 1.6) { sleighTrail.splice(i, 1); continue; }
    }
    for (const p of sleighTrail) {
      if (n >= SLEIGH_TRAIL) break;
      stPos[n * 3] = p.x + Math.sin(p.life * 5 + n) * 0.05;
      stPos[n * 3 + 1] = p.y - p.life * 0.3;
      stPos[n * 3 + 2] = p.z;
      n++;
    }
    stGeo.setDrawRange(0, n);
    stGeo.attributes.position.needsUpdate = true;
  };

  return api;
}
