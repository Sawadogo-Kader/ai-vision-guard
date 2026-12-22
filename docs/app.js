// AI Vision Guard : floutage des visages en direct, dans le navigateur.
// Caméra -> modèle ONNX (onnxruntime-web) -> règles + ByteTrack -> flou -> affichage.
// Une image n'est affichée qu'APRÈS avoir été floutée : aucun visage net à l'écran.

import { ByteTrack, decode, expandBox, filterShapes, inputSize, toTensorData } from "./detector.js";

const ORT_VERSION = "1.20.1";
const MAX_FRAME = 960;     // taille max de l'image affichée (grand côté)
const LOW = 0.1;           // ByteTrack : score min pour prolonger un visage suivi
const KEEP = 5;            // un visage perdu reste flouté 5 analyses
const EXPAND = 1.2;        // boîtes élargies de 20 %

const $ = (id) => document.getElementById(id);
const video = $("video");
const view = $("view");
const vctx = view.getContext("2d");
const frame = document.createElement("canvas");             // image en cours de traitement
const fctx = frame.getContext("2d", { willReadFrequently: true });
const input = document.createElement("canvas");             // image réduite pour le modèle
const ictx = input.getContext("2d", { willReadFrequently: true });
const tiny = document.createElement("canvas");              // pour flouter / pixelliser
const tctx = tiny.getContext("2d");

const state = {
  session: null, backend: "", stream: null, facing: "environment",
  mode: "blur", debug: false, thr: 0.3, size: 416, running: false,
  tracker: new ByteTrack({ high: 0.3, low: LOW }),
  fps: 0, ms: 0, faces: 0, recorder: null, chunks: [],
};

// ---------- Chargement du modèle ----------

async function loadModel() {
  ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
  ort.env.wasm.numThreads = 1;     // GitHub Pages ne permet pas le multi-thread WASM
  const tries = navigator.gpu ? [["webgpu"], ["wasm"]] : [["wasm"]];
  for (const providers of tries) {
    try {
      const session = await ort.InferenceSession.create("face.onnx", { executionProviders: providers });
      // un premier passage pour vérifier que le backend fonctionne vraiment
      await session.run({ image: new ort.Tensor("float32", new Float32Array(3 * 64 * 64), [1, 3, 64, 64]) });
      state.session = session;
      state.backend = providers[0].toUpperCase();
      return;
    } catch (e) {
      console.warn(`Backend ${providers[0]} indisponible`, e);
    }
  }
  throw new Error("Impossible de charger le modèle");
}

// ---------- Caméra ----------

async function startCamera() {
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  state.stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: state.facing, width: { ideal: 1280 }, height: { ideal: 720 } },
  });
  video.srcObject = state.stream;
  await video.play();
  view.classList.toggle("mirror", state.facing === "user");
  state.tracker.reset();
}

// ---------- Anonymisation d'une zone ----------

function anonymize(ctx, box) {
  const [x1, y1, x2, y2] = box.map(Math.round);
  const w = x2 - x1, h = y2 - y1;
  if (w < 2 || h < 2) return;
  // On réduit la zone à quelques pixels puis on l'agrandit :
  //   lissage activé -> flou ; lissage désactivé -> pixellisation
  const tw = Math.min(w, state.mode === "pixel" ? 8 : 6);   // 8 blocs ou flou très fort
  const th = Math.max(1, Math.round((tw * h) / w));
  tiny.width = tw; tiny.height = th;
  tctx.imageSmoothingEnabled = true;
  tctx.drawImage(frame, x1, y1, w, h, 0, 0, tw, th);
  ctx.imageSmoothingEnabled = state.mode !== "pixel";
  ctx.drawImage(tiny, 0, 0, tw, th, x1, y1, w, h);
  ctx.imageSmoothingEnabled = true;
}

// ---------- Boucle principale ----------

async function step() {
  if (!state.running) return;
  if (video.readyState < 2) { requestAnimationFrame(step); return; }
  const t0 = performance.now();

  // 1. Copier l'image de la caméra (non affichée)
  const s = Math.min(1, MAX_FRAME / Math.max(video.videoWidth, video.videoHeight));
  const W = Math.round(video.videoWidth * s), H = Math.round(video.videoHeight * s);
  if (frame.width !== W || frame.height !== H) { frame.width = W; frame.height = H; }
  fctx.drawImage(video, 0, 0, W, H);

  // 2. Perception : le modèle sur une version réduite
  const [iw, ih] = inputSize(W, H, state.size);
  if (input.width !== iw || input.height !== ih) { input.width = iw; input.height = ih; }
  ictx.drawImage(frame, 0, 0, iw, ih);
  const pixels = ictx.getImageData(0, 0, iw, ih).data;
  const tensor = new ort.Tensor("float32", toTensorData(pixels, iw, ih), [1, 3, ih, iw]);
  const out = await state.session.run({ image: tensor });
  const det = decode(out.hm.data, out.wh.data, out.off.data, ih / 4, iw / 4, LOW);

  // 3. Décision : règles + suivi, dans les coordonnées de l'image affichée
  const sx = W / iw, sy = H / ih;
  det.boxes = det.boxes.map((b) => [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]);
  const { boxes, scores } = filterShapes(det.boxes, det.scores);
  state.tracker.high = state.thr;
  const tracks = state.tracker.update(boxes, scores).filter((t) => t.lost <= KEEP);

  // 4. Anonymiser, PUIS afficher
  for (const t of tracks) anonymize(fctx, expandBox(t.box, EXPAND, W, H));
  if (state.debug) {
    fctx.lineWidth = 2;
    fctx.font = "bold 13px 'Courier New', monospace";
    for (const t of tracks) {
      const [x1, y1, x2, y2] = t.box;
      fctx.strokeStyle = fctx.fillStyle = t.lost === 0 ? "#00cc00" : "#ff8800";
      fctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      fctx.fillText(String(t.id), x1 + 2, Math.max(y1 - 4, 12));
    }
  }
  if (view.width !== W || view.height !== H) { view.width = W; view.height = H; }
  vctx.drawImage(frame, 0, 0);

  // 5. Statistiques
  const dt = performance.now() - t0;
  state.ms = state.ms ? 0.9 * state.ms + 0.1 * dt : dt;
  state.faces = tracks.length;
  $("stats").textContent =
    `FPS     : ${(1000 / state.ms).toFixed(1)}\n` +
    `Temps   : ${state.ms.toFixed(0)} ms\n` +
    `Visages : ${state.faces}\n` +
    `Moteur  : ${state.backend} ${iw}x${ih}`;

  requestAnimationFrame(step);
}

// ---------- Enregistrement de la vidéo anonymisée ----------

function toggleRecord() {
  if (state.recorder) { state.recorder.stop(); return; }
  if (!view.captureStream || typeof MediaRecorder === "undefined") {
    alert("L'enregistrement n'est pas pris en charge par ce navigateur.");
    return;
  }
  const type = ["video/mp4", "video/webm;codecs=vp9", "video/webm"].find((t) => MediaRecorder.isTypeSupported(t));
  const rec = new MediaRecorder(view.captureStream(30), type ? { mimeType: type } : undefined);
  state.chunks = [];
  rec.ondataavailable = (e) => e.data.size && state.chunks.push(e.data);
  rec.onstop = () => {
    const blob = new Blob(state.chunks, { type: rec.mimeType });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `video_anonyme.${rec.mimeType.includes("mp4") ? "mp4" : "webm"}`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
    state.recorder = null;
    $("record").textContent = "Enregistrer"; $("record").classList.remove("on");
    $("rec-dot").style.display = "none";
  };
  rec.start();
  state.recorder = rec;
  $("record").textContent = "Arreter"; $("record").classList.add("on");
  $("rec-dot").style.display = "block";
}

// ---------- Interface ----------

$("start").onclick = async () => {
  try {
    $("status").textContent = "Camera ......... ouverture...";
    await startCamera();
    $("intro").style.display = "none";
    for (const id of ["view", "stats"]) $(id).style.display = "block";
    $("bar").style.display = "block";
    state.running = true;
    requestAnimationFrame(step);
  } catch (e) {
    $("status").textContent = `Camera ......... ERREUR\n> ${e.message}`;
  }
};

$("flip").onclick = async () => {
  state.facing = state.facing === "user" ? "environment" : "user";
  await startCamera();
};

$("mode").onclick = () => {
  state.mode = state.mode === "blur" ? "pixel" : "blur";
  $("mode").textContent = state.mode === "blur" ? "Flou" : "Pixels";
};

$("debug").onclick = () => {
  state.debug = !state.debug;
  $("debug").classList.toggle("on", state.debug);
};

$("record").onclick = toggleRecord;

$("thr").oninput = (e) => {
  state.thr = parseFloat(e.target.value);
  $("thr-val").textContent = state.thr.toFixed(2);
};

$("size").onchange = (e) => {
  state.size = parseInt(e.target.value, 10);
  state.tracker.reset();
};

(async () => {
  if (!window.isSecureContext || !navigator.mediaDevices) {
    $("status").textContent = "ERREUR : la camera necessite HTTPS.";
  }
  try {
    await loadModel();
    $("start").disabled = false;
    $("start").textContent = "[ Demarrer la camera ]";
    $("status").textContent = `Modele ......... OK (${state.backend})`;
  } catch (e) {
    $("start").textContent = "[ Erreur ]";
    $("status").textContent = `Modele ......... ERREUR\n> ${e.message}`;
  }
})();
