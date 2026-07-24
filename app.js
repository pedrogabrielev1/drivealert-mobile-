import {
  FaceLandmarker,
  FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/vision_bundle.mjs";

const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const SETTINGS_KEY = "drivealert.mobile.settings.v1";

const CONFIG = {
  calibrationMs: 7000,
  detectIntervalMs: 85,
  immediateEyeMs: 1300,
  immediateComboMs: 650,
  missingAfterRiskMs: 750,
  headEventMs: 3000,
  yawnEventMs: 1600,
  recoveryIntervalMs: 3000,
  emergencyClearMs: 2500,
  alarmRefreshMs: 1000,
  blinkWindowMs: 30000,
  blinkLimit: 18,
  perclosWindowMs: 30000,
  perclosTrigger: 0.35
};

const POINTS = {
  longEyes: 35,
  yawn: 18,
  head: 12,
  excessiveBlinks: 10,
  perclos: 20
};

const LEFT_EYE = [33, 160, 158, 133, 153, 144];
const RIGHT_EYE = [362, 385, 387, 263, 373, 380];

const dom = {
  camera: document.querySelector("#camera"),
  placeholder: document.querySelector("#cameraPlaceholder"),
  faceBadge: document.querySelector("#faceBadge"),
  mqttBadge: document.querySelector("#mqttBadge"),
  stateCard: document.querySelector("#stateCard"),
  stateText: document.querySelector("#stateText"),
  eventText: document.querySelector("#eventText"),
  scoreValue: document.querySelector("#scoreValue"),
  scoreBar: document.querySelector("#scoreBar"),
  eyeDuration: document.querySelector("#eyeDuration"),
  headDuration: document.querySelector("#headDuration"),
  earValue: document.querySelector("#earValue"),
  mouthValue: document.querySelector("#mouthValue"),
  perclosValue: document.querySelector("#perclosValue"),
  blinkValue: document.querySelector("#blinkValue"),
  startButton: document.querySelector("#startButton"),
  calibrateButton: document.querySelector("#calibrateButton"),
  testButton: document.querySelector("#testButton"),
  stopButton: document.querySelector("#stopButton"),
  settingsButton: document.querySelector("#settingsButton"),
  settingsDialog: document.querySelector("#settingsDialog"),
  settingsForm: document.querySelector("#settingsForm"),
  closeSettings: document.querySelector("#closeSettings"),
  brokerUrl: document.querySelector("#brokerUrl"),
  mqttUser: document.querySelector("#mqttUser"),
  mqttPassword: document.querySelector("#mqttPassword"),
  deviceId: document.querySelector("#deviceId")
};

let faceLandmarker = null;
let stream = null;
let running = false;
let mqttClient = null;
let wakeLock = null;
let lastDetectAt = 0;
let lastVideoTime = -1;
let latestEspStatusAt = 0;

let calibration = createCalibration();
let state = createDetectorState();

function createCalibration() {
  return {
    active: false,
    startedAt: 0,
    samplesEar: [],
    samplesMouth: [],
    samplesHead: [],
    earNormal: 0.28,
    mouthNormal: 0.02,
    headNormal: 0.22,
    eyeLimit: 0.20,
    mouthLimit: 0.075,
    headLimit: 0.275
  };
}

function createDetectorState() {
  return {
    score: 0,
    earSmooth: null,
    mouthSmooth: null,
    headSmooth: null,
    eyeStart: null,
    headStart: null,
    yawnStart: null,
    eyeCounted: false,
    headCounted: false,
    yawnCounted: false,
    lastFaceAt: 0,
    lastRiskAt: 0,
    safeSince: null,
    emergency: false,
    emergencyReason: "",
    lastAlarmPublishAt: 0,
    lastRecoveryAt: performance.now(),
    lastPerclosPenaltyAt: 0,
    blinks: [],
    blinkTotal: 0,
    eyeSamples: [],
    lastEyeSampleAt: 0,
    perclos: 0,
    lastEvent: "Nenhum"
  };
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function median(values) {
  if (!values.length) return 0;
  const ordered = [...values].sort((a, b) => a - b);
  const middle = Math.floor(ordered.length / 2);
  return ordered.length % 2
    ? ordered[middle]
    : (ordered[middle - 1] + ordered[middle]) / 2;
}

function ema(previous, current, alpha) {
  return previous == null ? current : previous * (1 - alpha) + current * alpha;
}

function pixelPoint(landmark) {
  return {
    x: landmark.x * dom.camera.videoWidth,
    y: landmark.y * dom.camera.videoHeight
  };
}

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function calculateEar(indices, landmarks) {
  const points = indices.map(index => pixelPoint(landmarks[index]));
  const a = distance(points[1], points[5]);
  const b = distance(points[2], points[4]);
  const c = distance(points[0], points[3]);
  return c > 0 ? (a + b) / (2 * c) : 0;
}

function calculateMouth(landmarks) {
  const left = pixelPoint(landmarks[61]);
  const right = pixelPoint(landmarks[291]);
  const top = pixelPoint(landmarks[13]);
  const bottom = pixelPoint(landmarks[14]);
  const width = distance(left, right);
  return width > 0 ? distance(top, bottom) / width : 0;
}

function calculateHeadMetric(landmarks) {
  const eyeY = (landmarks[159].y + landmarks[386].y) / 2;
  const faceHeight = Math.abs(landmarks[152].y - landmarks[10].y);
  if (faceHeight <= 0) return 0;
  return (landmarks[1].y - eyeY) / faceHeight;
}

function secondsSince(start, now) {
  return start == null ? 0 : Math.max(0, (now - start) / 1000);
}

function setEvent(text) {
  state.lastEvent = text;
  dom.eventText.textContent = text;
}

function addScore(points, reason) {
  state.score = clamp(state.score + points, 0, 100);
  setEvent(`${reason}: +${points}`);
}

function startCalibration() {
  calibration = createCalibration();
  calibration.active = true;
  calibration.startedAt = performance.now();
  state = createDetectorState();
  publishCommand("PARAR");
  updateMainState("CALIBRANDO", "Olhe para frente, olhos abertos e boca fechada.", "warning");
}

function updateCalibration(ear, mouth, head, now) {
  calibration.samplesEar.push(ear);
  calibration.samplesMouth.push(mouth);
  calibration.samplesHead.push(head);

  const progress = clamp((now - calibration.startedAt) / CONFIG.calibrationMs, 0, 1);
  updateMainState("CALIBRANDO", `Fique reto: ${Math.round(progress * 100)}%`, "warning");

  if (progress < 1 || calibration.samplesEar.length < 35) return;

  calibration.earNormal = median(calibration.samplesEar);
  calibration.mouthNormal = median(calibration.samplesMouth);
  calibration.headNormal = median(calibration.samplesHead);
  calibration.eyeLimit = clamp(calibration.earNormal * 0.72, 0.15, 0.235);
  calibration.mouthLimit = clamp(calibration.mouthNormal + 0.055, 0.055, 0.14);
  calibration.headLimit = calibration.headNormal + 0.052;
  calibration.active = false;

  setEvent("Calibração concluída");
}

function registerEyeSample(closed, now) {
  if (now - state.lastEyeSampleAt < 100) return;
  state.lastEyeSampleAt = now;
  state.eyeSamples.push({ time: now, closed });
  const cutoff = now - CONFIG.perclosWindowMs;
  state.eyeSamples = state.eyeSamples.filter(sample => sample.time >= cutoff);
  if (state.eyeSamples.length) {
    const closedCount = state.eyeSamples.filter(sample => sample.closed).length;
    state.perclos = closedCount / state.eyeSamples.length;
  }
}

function processEyes(closed, now) {
  if (closed) {
    if (state.eyeStart == null) {
      state.eyeStart = now;
      state.eyeCounted = false;
    }
    state.lastRiskAt = now;

    const duration = now - state.eyeStart;
    if (duration >= 900 && !state.eyeCounted) {
      addScore(POINTS.longEyes, "Fechamento prolongado");
      state.eyeCounted = true;
    }
  } else {
    if (state.eyeStart != null) {
      const duration = now - state.eyeStart;
      if (duration >= 80 && duration <= 700) {
        state.blinkTotal += 1;
        state.blinks.push(now);
      }
    }
    state.eyeStart = null;
    state.eyeCounted = false;
  }

  const cutoff = now - CONFIG.blinkWindowMs;
  state.blinks = state.blinks.filter(timestamp => timestamp >= cutoff);
  if (state.blinks.length >= CONFIG.blinkLimit) {
    addScore(POINTS.excessiveBlinks, "Piscadas excessivas");
    state.blinks = [];
  }
}

function processHead(headDown, eyeClosed, now) {
  if (headDown) {
    state.lastRiskAt = now;
    if (state.headStart == null) {
      state.headStart = now;
      state.headCounted = false;
    }
    if (now - state.headStart >= CONFIG.headEventMs && !state.headCounted) {
      addScore(POINTS.head + (eyeClosed ? 8 : 0), "Cabeça baixa prolongada");
      state.headCounted = true;
    }
  } else {
    state.headStart = null;
    state.headCounted = false;
  }
}

function processYawn(yawning, mouthValue, now) {
  if (yawning) {
    if (state.yawnStart == null) {
      state.yawnStart = now;
      state.yawnCounted = false;
    }
    const strongOpening = mouthValue > calibration.mouthLimit + 0.018;
    if (now - state.yawnStart >= CONFIG.yawnEventMs && strongOpening && !state.yawnCounted) {
      addScore(POINTS.yawn, "Bocejo detectado");
      state.yawnCounted = true;
    }
  } else {
    state.yawnStart = null;
    state.yawnCounted = false;
  }
}

function processPerclos(now) {
  const hasFullWindow = state.eyeSamples.length >= 150;
  if (
    hasFullWindow &&
    state.perclos >= CONFIG.perclosTrigger &&
    now - state.lastPerclosPenaltyAt >= CONFIG.perclosWindowMs
  ) {
    addScore(POINTS.perclos, "PERCLOS elevado");
    state.lastPerclosPenaltyAt = now;
  }
}

function recoverIfSafe(safe, now) {
  if (!safe) {
    state.lastRecoveryAt = now;
    return;
  }
  if (now - state.lastRecoveryAt >= CONFIG.recoveryIntervalMs) {
    state.score = Math.max(0, state.score - 1);
    state.lastRecoveryAt = now;
  }
}

function activateEmergency(reason, now) {
  if (!state.emergency) setEvent(reason);
  state.emergency = true;
  state.emergencyReason = reason;
  state.safeSince = null;
  if (now - state.lastAlarmPublishAt >= CONFIG.alarmRefreshMs) {
    publishCommand("ALARME");
    state.lastAlarmPublishAt = now;
  }
}

function updateEmergency(facePresent, eyeClosed, headDown, now) {
  const eyeMs = state.eyeStart == null ? 0 : now - state.eyeStart;
  const comboStart = eyeClosed && headDown ? Math.max(state.eyeStart ?? now, state.headStart ?? now) : null;
  const comboMs = comboStart == null ? 0 : now - comboStart;

  if (eyeMs >= CONFIG.immediateEyeMs) {
    activateEmergency("EMERGÊNCIA: olhos fechados", now);
  } else if (comboMs >= CONFIG.immediateComboMs) {
    activateEmergency("EMERGÊNCIA: olhos fechados e cabeça baixa", now);
  } else if (state.score >= 100) {
    activateEmergency("EMERGÊNCIA: fadiga crítica", now);
  } else if (!facePresent && now - state.lastRiskAt < 1400 && now - state.lastFaceAt >= CONFIG.missingAfterRiskMs) {
    activateEmergency("EMERGÊNCIA: rosto perdido após sinal de risco", now);
  }

  if (!state.emergency) return;

  if (now - state.lastAlarmPublishAt >= CONFIG.alarmRefreshMs) {
    publishCommand("ALARME");
    state.lastAlarmPublishAt = now;
  }

  const safe = facePresent && !eyeClosed && !headDown;
  if (safe) {
    if (state.safeSince == null) state.safeSince = now;
    if (now - state.safeSince >= CONFIG.emergencyClearMs) {
      state.emergency = false;
      state.emergencyReason = "";
      state.safeSince = null;
      publishCommand("PARAR");
      setEvent("Condição segura confirmada");
    }
  } else {
    state.safeSince = null;
  }
}

function processFace(landmarks, now) {
  state.lastFaceAt = now;

  const leftEar = calculateEar(LEFT_EYE, landmarks);
  const rightEar = calculateEar(RIGHT_EYE, landmarks);
  const ear = (leftEar + rightEar) / 2;
  const mouth = calculateMouth(landmarks);
  const head = calculateHeadMetric(landmarks);

  state.earSmooth = ema(state.earSmooth, ear, 0.28);
  state.mouthSmooth = ema(state.mouthSmooth, mouth, 0.18);
  state.headSmooth = ema(state.headSmooth, head, 0.12);

  if (calibration.active) {
    updateCalibration(state.earSmooth, state.mouthSmooth, state.headSmooth, now);
    updateMetrics(false, false, now);
    return;
  }

  const eyeClosed = state.earSmooth < calibration.eyeLimit;
  const yawning = state.mouthSmooth > calibration.mouthLimit;
  const headDown = state.headSmooth > calibration.headLimit;

  registerEyeSample(eyeClosed, now);
  processEyes(eyeClosed, now);
  processHead(headDown, eyeClosed, now);
  processYawn(yawning, state.mouthSmooth, now);
  processPerclos(now);

  const safe = !eyeClosed && !yawning && !headDown;
  recoverIfSafe(safe, now);
  if (safe && state.score < 35) {
    calibration.headNormal = ema(calibration.headNormal, state.headSmooth, 0.002);
    calibration.headLimit = calibration.headNormal + 0.052;
  }

  updateEmergency(true, eyeClosed, headDown, now);
  updateMetrics(eyeClosed, headDown, now);

  dom.faceBadge.textContent = eyeClosed || headDown ? "Sinal de risco" : "Rosto detectado";
  dom.faceBadge.className = `badge ${eyeClosed || headDown ? "risk" : "detected"}`;
}

function processMissingFace(now) {
  if (now - state.lastEyeSampleAt >= 100) {
    state.lastEyeSampleAt = now;
    state.eyeSamples.push({ time: now, closed: false });
    const cutoff = now - CONFIG.perclosWindowMs;
    state.eyeSamples = state.eyeSamples.filter(sample => sample.time >= cutoff);
  }
  updateEmergency(false, false, false, now);
  dom.faceBadge.textContent = "Rosto não detectado";
  dom.faceBadge.className = "badge neutral";
  updateMetrics(false, false, now);
}

function updateMetrics(eyeClosed, headDown, now) {
  dom.eyeDuration.textContent = `${secondsSince(state.eyeStart, now).toFixed(2).replace(".", ",")} s`;
  dom.headDuration.textContent = `${secondsSince(state.headStart, now).toFixed(2).replace(".", ",")} s`;
  dom.earValue.textContent = (state.earSmooth ?? 0).toFixed(3).replace(".", ",");
  dom.mouthValue.textContent = (state.mouthSmooth ?? 0).toFixed(3).replace(".", ",");
  dom.perclosValue.textContent = `${Math.round(state.perclos * 100)}%`;
  dom.blinkValue.textContent = String(state.blinkTotal);
  dom.scoreValue.textContent = String(state.score);
  dom.scoreBar.style.width = `${state.score}%`;

  if (state.score >= 75) dom.scoreBar.style.background = "var(--danger)";
  else if (state.score >= 45) dom.scoreBar.style.background = "var(--warning)";
  else dom.scoreBar.style.background = "var(--normal)";

  if (state.emergency) {
    updateMainState("EMERGÊNCIA", state.emergencyReason, "danger");
  } else if (state.score >= 75) {
    updateMainState("PERIGO", state.lastEvent, "danger");
  } else if (state.score >= 45 || eyeClosed || headDown) {
    updateMainState("ATENÇÃO", state.lastEvent, "warning");
  } else if (!calibration.active) {
    updateMainState("ACORDADO", state.lastEvent, "normal");
  }
}

function updateMainState(title, description, className) {
  dom.stateText.textContent = title;
  dom.eventText.textContent = description;
  dom.stateCard.className = `state-card ${className}`;
}

async function createFaceLandmarker() {
  if (faceLandmarker) return faceLandmarker;
  updateMainState("CARREGANDO IA", "Baixando o modelo facial…", "warning");
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
  );

  const commonOptions = {
    baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
    runningMode: "VIDEO",
    numFaces: 1,
    minFaceDetectionConfidence: 0.55,
    minFacePresenceConfidence: 0.55,
    minTrackingConfidence: 0.55
  };

  try {
    faceLandmarker = await FaceLandmarker.createFromOptions(vision, commonOptions);
  } catch (error) {
    console.warn("GPU indisponível, usando CPU", error);
    commonOptions.baseOptions.delegate = "CPU";
    faceLandmarker = await FaceLandmarker.createFromOptions(vision, commonOptions);
  }
  return faceLandmarker;
}

async function startCamera() {
  if (running) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("O navegador não liberou a câmera. Abra o site por HTTPS.");
  }

  await createFaceLandmarker();
  stream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: "user",
      width: { ideal: 640 },
      height: { ideal: 480 },
      frameRate: { ideal: 24, max: 30 }
    },
    audio: false
  });

  dom.camera.srcObject = stream;
  await dom.camera.play();
  dom.placeholder.hidden = true;
  running = true;
  dom.startButton.textContent = "Executando";
  dom.startButton.disabled = true;
  await requestWakeLock();
  startCalibration();
  requestAnimationFrame(detectionLoop);
}

function stopCamera() {
  running = false;
  stream?.getTracks().forEach(track => track.stop());
  stream = null;
  dom.camera.srcObject = null;
  dom.placeholder.hidden = false;
  dom.startButton.textContent = "Iniciar";
  dom.startButton.disabled = false;
  publishCommand("PARAR");
  updateMainState("PARADO", "A análise foi interrompida.", "normal");
}

async function detectionLoop(timestamp) {
  if (!running) return;
  requestAnimationFrame(detectionLoop);

  if (timestamp - lastDetectAt < CONFIG.detectIntervalMs) return;
  if (dom.camera.readyState < 2 || dom.camera.currentTime === lastVideoTime) return;

  lastDetectAt = timestamp;
  lastVideoTime = dom.camera.currentTime;

  try {
    const result = faceLandmarker.detectForVideo(dom.camera, timestamp);
    if (result.faceLandmarks?.length) processFace(result.faceLandmarks[0], timestamp);
    else processMissingFace(timestamp);
  } catch (error) {
    console.error(error);
    updateMainState("ERRO NA IA", "Recarregue a página e tente novamente.", "danger");
  }
}

function normalizeBrokerUrl(value) {
  const trimmed = value.trim().replace(/\/$/, "");
  if (trimmed.startsWith("wss://") || trimmed.startsWith("ws://")) {
    return trimmed.endsWith("/mqtt") ? trimmed : `${trimmed}/mqtt`;
  }
  return `wss://${trimmed}:8884/mqtt`;
}

function loadSettings() {
  try {
    return JSON.parse(localStorage.getItem(SETTINGS_KEY)) ?? null;
  } catch {
    return null;
  }
}

function saveSettings(settings) {
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
}

function topic(suffix) {
  const settings = loadSettings();
  return settings ? `drivealert/${settings.deviceId}/${suffix}` : "";
}

function connectMqtt() {
  const settings = loadSettings();
  if (!settings) {
    dom.mqttBadge.textContent = "MQTT não configurado";
    dom.mqttBadge.className = "badge offline";
    return;
  }

  mqttClient?.end(true);
  const clientId = `drivealert-web-${settings.deviceId}-${Math.random().toString(16).slice(2, 8)}`;
  mqttClient = mqtt.connect(normalizeBrokerUrl(settings.brokerUrl), {
    username: settings.username,
    password: settings.password,
    clientId,
    clean: true,
    connectTimeout: 10000,
    reconnectPeriod: 3000,
    keepalive: 20
  });

  mqttClient.on("connect", () => {
    dom.mqttBadge.textContent = "MQTT conectado";
    dom.mqttBadge.className = "badge online";
    mqttClient.subscribe(topic("status"), { qos: 0 });
    publishCommand("PING");
  });

  mqttClient.on("reconnect", () => {
    dom.mqttBadge.textContent = "Reconectando…";
    dom.mqttBadge.className = "badge offline";
  });

  mqttClient.on("offline", () => {
    dom.mqttBadge.textContent = "MQTT offline";
    dom.mqttBadge.className = "badge offline";
  });

  mqttClient.on("error", error => {
    console.error("MQTT", error);
    const detail = error?.message || "erro desconhecido";
    dom.mqttBadge.textContent = `Erro MQTT: ${detail}`;
    dom.mqttBadge.className = "badge offline";
  });

  mqttClient.on("message", (receivedTopic, payload) => {
    if (receivedTopic !== topic("status")) return;
    latestEspStatusAt = Date.now();
    const message = payload.toString();
    dom.mqttBadge.textContent = message.includes("ONLINE") ? "ESP conectado" : message;
    dom.mqttBadge.className = "badge online";
  });
}

function publishCommand(command) {
  if (!mqttClient?.connected) return false;
  mqttClient.publish(topic("comando"), command, { qos: 0, retain: false });
  return true;
}

async function requestWakeLock() {
  try {
    if ("wakeLock" in navigator) wakeLock = await navigator.wakeLock.request("screen");
  } catch (error) {
    console.warn("Wake Lock indisponível", error);
  }
}

function fillSettingsForm() {
  const settings = loadSettings();
  if (!settings) return;
  dom.brokerUrl.value = settings.brokerUrl;
  dom.mqttUser.value = settings.username;
  dom.mqttPassword.value = settings.password;
  dom.deviceId.value = settings.deviceId;
}

dom.startButton.addEventListener("click", async () => {
  try {
    await startCamera();
  } catch (error) {
    console.error(error);
    updateMainState("NÃO INICIOU", error.message, "danger");
  }
});

dom.calibrateButton.addEventListener("click", () => {
  if (running) startCalibration();
});

dom.testButton.addEventListener("click", () => {
  const sent = publishCommand("ALARME");
  setEvent(sent ? "Teste de sirene enviado" : "MQTT não conectado");
});

dom.stopButton.addEventListener("click", () => {
  state.emergency = false;
  state.score = 0;
  publishCommand("PARAR");
  setEvent("Alarme interrompido manualmente");
  updateMetrics(false, false, performance.now());
});

dom.settingsButton.addEventListener("click", () => {
  fillSettingsForm();
  dom.settingsDialog.showModal();
});

dom.closeSettings.addEventListener("click", () => dom.settingsDialog.close());

dom.settingsForm.addEventListener("submit", event => {
  event.preventDefault();
  saveSettings({
    brokerUrl: dom.brokerUrl.value.trim(),
    username: dom.mqttUser.value.trim(),
    password: dom.mqttPassword.value,
    deviceId: dom.deviceId.value.trim()
  });
  dom.settingsDialog.close();
  connectMqtt();
});

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && running) requestWakeLock();
});

window.setInterval(() => {
  if (latestEspStatusAt && Date.now() - latestEspStatusAt > 15000) {
    dom.mqttBadge.textContent = "ESP sem resposta";
    dom.mqttBadge.className = "badge offline";
  }
}, 3000);

if (!loadSettings()) dom.settingsDialog.showModal();
else connectMqtt();
