// 蔬菜/水稻/果树 害虫识别 —— 分层前端（先选作物，再识别）
import * as ort from "./ort.min.mjs";
import { CROPS } from "./labels.js";

ort.env.wasm.wasmPaths = "./";

const MEAN = [0.485, 0.456, 0.406];
const STD  = [0.229, 0.224, 0.225];
const IMG_SIZE = 224;
const RESIZE = 256;
const CONF_THRESHOLD = 0.6;   // 置信度低于此值 → 无法识别

let session = null;
let currentCrop = null;
let inputName = "input";
let outputName = "output";
let hasImage = false;
let chatHistory = [];      // 可见对话（渲染用）
let contextMessages = [];  // 幕后上下文：图片+说明，只发给 AI，不显示
let currentCropKey = null;
let sessions = {};

const $ = (id) => document.getElementById(id);

// 选择作物 → 加载对应模型
async function selectCrop(key) {
  currentCropKey = key;
  $("cropSelect").hidden = true;
  $("main").hidden = false;
  $("recognizeBtn").disabled = true;
  $("preciseBtn").disabled = true;
  $("result").hidden = true;
  $("preciseResult").hidden = true;

  if (key === "general") {
    currentCrop = null;
    $("cropTitle").textContent = "通用识别（全部作物）";
    $("status").textContent = "正在加载 3 个模型…";
    try {
      sessions = {};
      for (const k of ["veg", "rice", "fruit"]) {
        sessions[k] = await ort.InferenceSession.create(CROPS[k].model, { executionProviders: ["wasm"] });
      }
      $("status").textContent = "✅ 通用识别已就绪（3 个模型）";
    } catch (e) {
      $("status").textContent = "❌ 模型加载失败: " + e.message;
      console.error(e);
      return;
    }
  } else {
    currentCrop = CROPS[key];
    $("cropTitle").textContent = currentCrop.cn + "害虫识别";
    $("status").textContent = `正在加载「${currentCrop.cn}」模型…`;
    try {
      session = await ort.InferenceSession.create(currentCrop.model, { executionProviders: ["wasm"] });
      inputName = session.inputNames[0];
      outputName = session.outputNames[0];
      $("status").textContent = `✅「${currentCrop.cn}」模型已就绪`;
    } catch (e) {
      $("status").textContent = "❌ 模型加载失败: " + e.message;
      console.error(e);
      return;
    }
  }
  if (hasImage) { $("recognizeBtn").disabled = false; $("preciseBtn").disabled = false; }
}

function backToCrop() {
  $("main").hidden = true;
  $("cropSelect").hidden = false;
  session = null;
  currentCrop = null;
  $("recognizeBtn").disabled = true;
  $("preciseBtn").disabled = true;
  $("result").hidden = true;
  $("preciseResult").hidden = true;
  $("status").textContent = "";
}

function preprocess(img) {
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  const scale = RESIZE / Math.min(w, h);
  const nw = Math.round(w * scale), nh = Math.round(h * scale);
  const c1 = document.createElement("canvas");
  c1.width = nw; c1.height = nh;
  c1.getContext("2d").drawImage(img, 0, 0, nw, nh);
  const cx = Math.floor((nw - IMG_SIZE) / 2), cy = Math.floor((nh - IMG_SIZE) / 2);
  const c2 = document.createElement("canvas");
  c2.width = IMG_SIZE; c2.height = IMG_SIZE;
  c2.getContext("2d").drawImage(c1, cx, cy, IMG_SIZE, IMG_SIZE, 0, 0, IMG_SIZE, IMG_SIZE);
  const { data } = c2.getContext("2d").getImageData(0, 0, IMG_SIZE, IMG_SIZE);
  const input = new Float32Array(3 * IMG_SIZE * IMG_SIZE);
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < IMG_SIZE * IMG_SIZE; i++) {
      input[c * IMG_SIZE * IMG_SIZE + i] = (data[i * 4 + c] / 255 - MEAN[c]) / STD[c];
    }
  }
  return new ort.Tensor("float32", input, [1, 3, IMG_SIZE, IMG_SIZE]);
}

function softmax(logits) {
  const m = Math.max(...logits);
  const exps = logits.map((x) => Math.exp(x - m));
  const s = exps.reduce((a, b) => a + b, 0);
  return exps.map((x) => x / s);
}

async function recognize() {
  if (!hasImage) return;
  $("status").textContent = "识别中…";
  $("result").hidden = true;
  await new Promise((r) => setTimeout(r, 30));
  const tensor = preprocess($("preview"));

  if (currentCropKey === "general") {
    let best = null;
    const others = [];
    for (const k of ["veg", "rice", "fruit"]) {
      const sess = sessions[k];
      const results = await sess.run({ [sess.inputNames[0]]: tensor });
      const probs = softmax(Array.from(results[sess.outputNames[0]].data));
      const ranked = probs.map((p, i) => ({ p, i })).sort((a, b) => b.p - a.p);
      const info = CROPS[k].info[CROPS[k].classes[ranked[0].i]];
      const entry = { crop: CROPS[k].cn, p: ranked[0].p, info };
      others.push(entry);
      if (!best || entry.p > best.p) best = entry;
    }
    if (best.p < CONF_THRESHOLD) {
      $("topName").textContent = "无法识别";
      $("topConf").textContent = "置信度仅 " + (best.p * 100).toFixed(1) + "%";
      $("advice").textContent = "这可能不是农业害虫，或图片不清晰。请拍得更近、更清楚再试。";
      $("others").innerHTML = "";
    } else {
      $("topName").textContent = best.info.cn;
      $("topConf").textContent = `置信度 ${(best.p * 100).toFixed(1)}%（${best.crop}）`;
      $("advice").textContent = (best.info.cn === "非害虫" ? "" : "防治建议：") + best.info.advice;
      $("others").innerHTML = others.map((o) => `<div class="other-item"><span>${o.crop}·${o.info.cn}</span><span>${(o.p * 100).toFixed(1)}%</span></div>`).join("");
    }
    $("status").textContent = "识别完成";
    $("result").hidden = false;
    return;
  }

  if (!session || !currentCrop) return;
  const results = await session.run({ [inputName]: tensor });
  const logits = Array.from(results[outputName].data);
  const probs = softmax(logits);
  const ranked = probs.map((p, i) => ({ p, i })).sort((a, b) => b.p - a.p);

  const top = ranked[0];
  if (top.p < CONF_THRESHOLD) {
    $("topName").textContent = "无法识别";
    $("topConf").textContent = "置信度仅 " + (top.p * 100).toFixed(1) + "%";
    $("advice").textContent = "这可能不是" + currentCrop.cn + "害虫，或图片不清晰。请拍得更近、更清楚再试。";
    $("others").innerHTML = "";
    $("status").textContent = "识别完成";
    $("result").hidden = false;
    return;
  }

  const topInfo = currentCrop.info[currentCrop.classes[top.i]];
  $("topName").textContent = topInfo.cn;
  $("topConf").textContent = "置信度 " + (top.p * 100).toFixed(1) + "%";
  $("advice").textContent = (topInfo.cn === "非害虫" ? "" : "防治建议：") + topInfo.advice;

  let others = "";
  for (const r of ranked.slice(1, 3)) {
    const info = currentCrop.info[currentCrop.classes[r.i]];
    others += `<div class="other-item"><span>${info.cn}</span><span>${(r.p * 100).toFixed(1)}%</span></div>`;
  }
  $("others").innerHTML = others;
  $("status").textContent = "识别完成";
  $("result").hidden = false;
}

// ===== AI 增强（调通义千问大模型）=====
const DEFAULT_API_KEY = "";   // 不内置密钥；首次使用请在网页「设置」里填自己的通义千问 API Key

function getSettings() {
  return {
    api_key: localStorage.getItem("api_key") || DEFAULT_API_KEY,
    stream_enabled: localStorage.getItem("stream_enabled") !== "0",
  };
}

const QWEN_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions";

async function callQwen(model, messages) {
  const s = getSettings();
  try {
    const res = await fetch(QWEN_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json", "Authorization": "Bearer " + s.api_key },
      body: JSON.stringify({ model, messages: cleanMessages(messages) }),
    });
    const data = await res.json();
    if (data.choices && data.choices[0]) {
      return { ok: true, content: data.choices[0].message.content };
    }
    return { ok: false, error: data.error ? (data.error.message || JSON.stringify(data.error)) : "未知错误" };
  } catch (e) {
    return { ok: false, error: e.message };
  }
}

async function streamQwen(model, messages, onDelta) {
  const s = getSettings();
  const res = await fetch(QWEN_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json", "Authorization": "Bearer " + s.api_key },
    body: JSON.stringify({ model, messages: cleanMessages(messages), stream: true }),
  });
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop();
    for (const line of lines) {
      const t = line.trim();
      if (!t.startsWith("data:")) continue;
      const payload = t.slice(5).trim();
      if (payload === "[DONE]") continue;
      try {
        const json = JSON.parse(payload);
        const delta = json.choices && json.choices[0] && json.choices[0].delta && json.choices[0].delta.content;
        if (delta) onDelta(delta);
      } catch (e) {}
    }
  }
}

function imageToBase64(img) {
  const canvas = document.createElement("canvas");
  canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
  canvas.getContext("2d").drawImage(img, 0, 0);
  return canvas.toDataURL("image/jpeg", 0.7);
}

function msgText(msg) {
  if (typeof msg.content === "string") return msg.content;
  const t = msg.content.find((c) => c.type === "text");
  return t ? t.text : "[图片]";
}

// 发给 API 前去掉 hidden 等额外字段，只保留 role/content
function cleanMessages(msgs) {
  return msgs.map((m) => ({ role: m.role, content: m.content }));
}

function renderChat() {
  let html = "";
  for (const msg of chatHistory) {
    if (msg.hidden) continue;  // 隐藏的幕后指令不显示
    const text = msgText(msg).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/\n/g, "<br>");
    const cls = msg.role === "assistant" ? "ai" : "user";
    html += `<div class="chat-msg ${cls}">${text}</div>`;
  }
  $("chatHistory").innerHTML = html;
  $("chatHistory").scrollTop = $("chatHistory").scrollHeight;
}

async function askQwen() {
  const s = getSettings();
  const apiMessages = [...contextMessages, ...chatHistory];
  chatHistory.push({ role: "assistant", content: "" });
  renderChat();
  const idx = chatHistory.length - 1;
  if (s.stream_enabled) {
    await streamQwen("qwen3.8-flash", apiMessages, (delta) => {
      chatHistory[idx].content += delta;
      renderChat();
    });
    if (!chatHistory[idx].content) chatHistory[idx].content = "（无内容）";
  } else {
    const data = await callQwen("qwen3.8-flash", apiMessages);
    chatHistory[idx].content = data.ok ? data.content : "（出错：" + (data.error || "") + "）";
    renderChat();
  }
}

// 精确识别：发图给 AI，只输出害虫名称
async function preciseRecognize() {
  if (!hasImage) return;
  $("preciseResult").hidden = false;
  $("aiAdviceBtn").hidden = true;
  $("chatPanel").hidden = true;
  $("preciseName").textContent = "识别中…";
  const base64 = imageToBase64($("preview"));

  // 带上本地快速识别的结果，让 AI 知道当前情况
  let context = `这是${currentCrop ? currentCrop.cn : "农田"}上的照片。`;
  const quickName = $("topName") ? $("topName").textContent : "";
  if (quickName && quickName !== "—" && quickName !== "无法识别") {
    context += `本地快速识别认为是「${quickName}」。`;
  }
  context += `如果是害虫，只输出害虫名称（2-8个字）；如果不是害虫，输出「非害虫」并写出照片里是什么（例如「非害虫：树叶」）。不要多余解释。`;

  contextMessages = [
    { role: "user", content: [
      { type: "text", text: context },
      { type: "image_url", image_url: { url: base64 } },
    ]},
  ];
  chatHistory = [];
  const data = await callQwen("qwen3.8-flash", [...contextMessages]);
  if (data.ok) {
    const answer = (data.content || "").trim();
    chatHistory.push({ role: "assistant", content: answer });
    $("preciseName").textContent = answer;
    if (answer.includes("非害虫")) {
      // 非害虫：不给防治方案，也不开对话窗口
      $("aiAdviceBtn").hidden = true;
      $("chatPanel").hidden = true;
    } else {
      // 害虫：直接打开可对话的 AI 窗口（AI 已带着图片和上下文）
      $("aiAdviceBtn").hidden = false;
      $("chatPanel").hidden = false;
      renderChat();
    }
  } else {
    $("preciseName").textContent = "识别失败：" + (data.error || "");
  }
}

// AI 详细方案：打开对话，追加固定提示词，之后可继续协商
async function aiAdvice() {
  if (!chatHistory.length) return;
  $("chatPanel").hidden = false;
  chatHistory.push({ role: "user", content: "请针对刚才识别的害虫，给出详细、实用的防治方案，分【化学防治】【生物防治】【物理防治】【预防措施】四类，简洁要点式，每类2-3条。", hidden: true });
  renderChat();
  await askQwen();
}

// 继续对话：用户自由提问
async function chatSend() {
  const text = $("chatInput").value.trim();
  if (!text || !chatHistory.length) return;
  chatHistory.push({ role: "user", content: text });
  $("chatInput").value = "";
  renderChat();
  await askQwen();
}

function loadFile(file) {
  if (!file) return;
  const url = URL.createObjectURL(file);
  const img = $("preview");
  img.onload = () => {
    hasImage = true;
    // 通用识别模式下 session 为空，改用 sessions（3 个模型）判断是否就绪
    const ready = session || (currentCropKey === "general" && sessions && Object.keys(sessions).length >= 3);
    if (ready) $("recognizeBtn").disabled = false;
    $("preciseBtn").disabled = false;
  };
  img.src = url;
  img.hidden = false;
  $("placeholder").hidden = true;
}

// ===== 设置页面 =====
let prevScreen = "cropSelect";
function openSettings() {
  prevScreen = $("main").hidden ? "cropSelect" : "main";
  $("cropSelect").hidden = true;
  $("main").hidden = true;
  $("settingsScreen").hidden = false;
  $("apiKeyInput").value = getSettings().api_key;
  $("streamToggle").checked = getSettings().stream_enabled;
}
function backFromSettings() {
  $("settingsScreen").hidden = true;
  if (prevScreen === "main") $("main").hidden = false;
  else $("cropSelect").hidden = false;
}
function saveSettings() {
  localStorage.setItem("api_key", $("apiKeyInput").value.trim());
  $("settingsStatus").textContent = "已保存";
  setTimeout(() => ($("settingsStatus").textContent = ""), 2000);
}
function clearCache() {
  location.reload();
}

$("settingsBtn").addEventListener("click", openSettings);
$("backFromSettings").addEventListener("click", backFromSettings);
$("saveSettings").addEventListener("click", saveSettings);
$("clearCache").addEventListener("click", clearCache);
$("streamToggle").addEventListener("change", () => {
  localStorage.setItem("stream_enabled", $("streamToggle").checked ? "1" : "0");
});

// ===== 防治措施知识库 =====
let knowledgeCrop = "veg";
function openKnowledge() {
  $("cropSelect").hidden = true;
  $("knowledgeScreen").hidden = false;
  renderPestList();
}
function backFromKnowledge() {
  $("knowledgeScreen").hidden = true;
  $("cropSelect").hidden = false;
}
function selectKnowledgeCrop(key) {
  knowledgeCrop = key;
  document.querySelectorAll(".crop-tab").forEach((t) => t.classList.toggle("active", t.dataset.crop === key));
  renderPestList();
}
function renderPestList() {
  const crop = CROPS[knowledgeCrop];
  const pests = crop.classes.filter((k) => k !== "non_pest");
  let html = "";
  for (const key of pests) {
    const info = crop.info[key];
    html += `<div class="pest-item"><div class="pest-header"><span>${info.cn}</span><span class="pest-arrow">▾</span></div><div class="pest-advice" hidden>${info.advice.replace(/\n/g, "<br>")}</div></div>`;
  }
  $("pestList").innerHTML = html;
  document.querySelectorAll(".pest-header").forEach((h) => {
    h.addEventListener("click", () => {
      const advice = h.nextElementSibling;
      advice.hidden = !advice.hidden;
      h.querySelector(".pest-arrow").textContent = advice.hidden ? "▾" : "▴";
    });
  });
}

$("btnKnowledge").addEventListener("click", openKnowledge);
$("backFromKnowledge").addEventListener("click", backFromKnowledge);
document.querySelectorAll(".crop-tab").forEach((t) => t.addEventListener("click", () => selectKnowledgeCrop(t.dataset.crop)));

$("btnGeneral").addEventListener("click", () => selectCrop("general"));
$("btnVeg").addEventListener("click", () => selectCrop("veg"));
$("btnRice").addEventListener("click", () => selectCrop("rice"));
$("btnFruit").addEventListener("click", () => selectCrop("fruit"));
$("backBtn").addEventListener("click", backToCrop);
$("backBtn2").addEventListener("click", backToCrop);
$("fileBtn").addEventListener("click", () => $("fileInput").click());
$("cameraBtn").addEventListener("click", () => $("cameraInput").click());
$("fileInput").addEventListener("change", (e) => loadFile(e.target.files[0]));
$("cameraInput").addEventListener("change", (e) => loadFile(e.target.files[0]));
$("recognizeBtn").addEventListener("click", recognize);
$("preciseBtn").addEventListener("click", preciseRecognize);
$("aiAdviceBtn").addEventListener("click", aiAdvice);
$("chatSend").addEventListener("click", chatSend);
$("chatInput").addEventListener("keydown", (e) => { if (e.key === "Enter") chatSend(); });
