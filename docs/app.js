// Browser demo: ResNet18 features (int8 QDQ ONNX) + logistic head in JS.
// Educational demo only - NOT a diagnosis.
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

let session = null;
let head = null;
let pendingImage = null;

const fileInput = document.getElementById('file');
const goBtn = document.getElementById('go');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d', { willReadFrequently: true });
const statusEl = document.getElementById('status');
const resultEl = document.getElementById('result');

function setStatus(msg) { statusEl.textContent = msg; }

async function init() {
  try {
    setStatus('Loading model (about 11 MB, once)...');
    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/';
    ort.env.wasm.numThreads = 1;
    const [h, s] = await Promise.all([
      fetch('./model/head.json').then(r => r.json()),
      ort.InferenceSession.create('./model/resnet18_features_qdq.onnx', { executionProviders: ['wasm'] }),
    ]);
    head = h;
    session = s;
    setStatus('Model ready. Choose a clear, close-up photo of a skin lesion.');
  } catch (e) {
    console.error(e);
    setStatus('Could not load the model in this browser: ' + e.message);
  }
}

fileInput.addEventListener('change', () => {
  const f = fileInput.files && fileInput.files[0];
  if (!f) return;
  const url = URL.createObjectURL(f);
  const img = new Image();
  img.onload = () => {
    pendingImage = img;
    // 256x256 stretch then center crop 224, matching torchvision Resize((256,256)) + CenterCrop(224)
    ctx.drawImage(img, 0, 0, 256, 256);
    canvas.style.display = 'block';
    goBtn.disabled = false;
    resultEl.style.display = 'none';
    setStatus('Photo loaded. Click Classify.');
    URL.revokeObjectURL(url);
  };
  img.onerror = () => setStatus('That file could not be read as an image.');
  img.src = url;
});

goBtn.addEventListener('click', async () => {
  if (!pendingImage || !session || !head) return;
  goBtn.disabled = true;
  setStatus('Running the model...');
  try {
    const size = 224;
    const off = 16;
    const data = new Float32Array(3 * size * size);
    const pixels = ctx.getImageData(0, 0, 256, 256).data;
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const p = ((y + off) * 256 + (x + off)) * 4;
        for (let c = 0; c < 3; c++) {
          const v = pixels[p + c] / 255;
          data[c * size * size + y * size + x] = (v - MEAN[c]) / STD[c];
        }
      }
    }
    const feeds = { pixel_values: new ort.Tensor('float32', data, [1, 3, size, size]) };
    const out = await session.run(feeds);
    const feats = out.features.data; // Float32Array of 512
    const probs = head.classes.map((_, c) => {
      let z = head.head.intercept[c];
      const coef = head.head.coef[c];
      for (let j = 0; j < feats.length; j++) {
        z += coef[j] * ((feats[j] - head.head.mean[j]) / head.head.scale[j]);
      }
      return z;
    });
    const m = Math.max(...probs);
    const exp = probs.map(z => Math.exp(z - m));
    const sum = exp.reduce((a, b) => a + b, 0);
    const p = exp.map(z => z / sum);
    const order = p.map((v, i) => i).sort((a, b) => p[b] - p[a]).slice(0, 3);
    render(order.map(i => ({ i, p: p[i] })));
    setStatus('');
  } catch (e) {
    console.error(e);
    setStatus('Something went wrong while classifying: ' + e.message);
  } finally {
    goBtn.disabled = false;
  }
});

function render(top) {
  const rows = top.map((o, k) => {
    const code = head.classes[o.i];
    const name = head.names[code];
    const risk = head.risk[code];
    const pct = (o.p * 100).toFixed(1);
    return `<tr><td>${k + 1}</td><td>${name}</td><td>${risk}</td><td>${pct}%</td>
      <td style="width:35%"><div class="bar" style="width:${Math.max(2, o.p * 100)}%"></div></td></tr>`;
  }).join('');
  document.getElementById('preds').innerHTML =
    '<tr><th>#</th><th>Possibility</th><th>Type</th><th>Probability</th><th></th></tr>' + rows;
  document.getElementById('lowconf').style.display = top[0].p < 0.6 ? 'block' : 'none';
  const code = head.classes[top[0].i];
  const f = head.facts[code];
  document.getElementById('info').innerHTML =
    `<p><strong>About ${head.names[code]}:</strong></p>
     <p>What it is: ${f.what}</p>
     <p>How it happens: ${f.how}</p>
     <p>What to do: ${f.next}</p>
     <div class="warn"><strong>NOT A DIAGNOSIS.</strong> This is general information from an educational demo, not medical advice. See a doctor about any real skin concern.</div>`;
  resultEl.style.display = 'block';
}

init();
