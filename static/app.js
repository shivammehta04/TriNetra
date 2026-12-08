const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const video = document.getElementById('video');
const overlay = document.getElementById('overlay');
const hrValue = document.getElementById('hrValue');
const statusText = document.getElementById('statusText');
const alertBox = document.getElementById('alertBox');
const chartCanvas = document.getElementById('signalChart');

// Chart.js setup
let signalChart = null;
function initChart(){
  if(!chartCanvas) return;
  const ctx = chartCanvas.getContext('2d');
  signalChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: [],
      datasets: [
        { label: 'Green', data: [], borderColor: '#34d399', tension: 0.2, fill: false, pointRadius: 0 },
        { label: 'Red', data: [], borderColor: '#fb7185', tension: 0.2, fill: false, pointRadius: 0 },
        { label: 'HR (bpm)', data: [], borderColor: '#60a5fa', tension: 0.2, fill: false, pointRadius: 0, yAxisID: 'y1' }
      ]
    },
    options: {
      animation: false,
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { beginAtZero: false, position: 'left' },
        y1: { beginAtZero: false, position: 'right', grid: { drawOnChartArea: false } }
      },
      plugins: { legend: { display: true } }
    }
  });
}

function padTo(n, arr){
  const pad = Math.max(0, n - (arr ? arr.length : 0));
  return Array(pad).fill(null).concat(arr || []);
}

let stream = null;
let captureInterval = null;
let canvas = document.createElement('canvas');
let ctx = canvas.getContext('2d');

function show(el){ el.classList.remove('hidden'); }
function hide(el){ el.classList.add('hidden'); }

startBtn.addEventListener('click', async () => {
  startBtn.disabled = true;
  statusText.innerText = 'Requesting camera permission...';
  try{
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' }, audio: false });
    video.srcObject = stream;
    await video.play();

    // Resize overlay and canvas
    overlay.width = video.videoWidth || 640;
    overlay.height = video.videoHeight || 480;
    canvas.width = overlay.width;
    canvas.height = overlay.height;

    document.getElementById('welcome').classList.add('hidden');
    show(document.getElementById('monitor'));
    statusText.innerText = 'Camera active — calculating...';

    // Start periodic capture and send to server
    captureInterval = setInterval(captureAndSend, 700);
  }catch(err){
    console.error('getUserMedia error', err);
    const name = err.name || 'Error';
    const message = err.message || '';
    statusText.innerText = `${name}: ${message}`;
    // Try to enumerate devices for debugging
    try{
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cams = devices.filter(d => d.kind === 'videoinput').map(d => d.label || d.deviceId);
      if(cams.length === 0){
        statusText.innerText += ' — No camera devices found.';
      } else {
        statusText.innerText += ` — Cameras: ${cams.join(', ')}`;
      }
    }catch(e){
      console.warn('enumerateDevices failed', e);
    }
    startBtn.disabled = false;
  }
});

stopBtn.addEventListener('click', () => {
  stopAll();
});

async function captureAndSend(){
  try{
    if(!video || video.readyState < 2) return;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    // Optionally draw guiding rectangle
    drawGuide();

    const dataUrl = canvas.toDataURL('image/jpeg', 0.7);
    const resp = await fetch('/process_frame', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: dataUrl })
    });
    const json = await resp.json();
    if(json.error){
      statusText.innerText = 'Processing error';
      console.error(json.error);
      return;
    }

    if(json.heart_rate){
      hrValue.innerText = `${Math.round(json.heart_rate)} bpm`;
      statusText.innerText = 'Monitoring';
    }
    if(json.alert){
      showAlert(json.alert);
    } else {
      hideAlert();
    }
    // Update live chart if signals present
    if(json.signals && signalChart){
      const g = json.signals.green || [];
      const r = json.signals.red || [];
      const hr = json.signals.hr_history || [];
      const n = Math.max(g.length, r.length, hr.length, 1);
      signalChart.data.labels = Array.from({length: n}, (_,i) => i - n + 1);
      signalChart.data.datasets[0].data = padTo(n, g);
      signalChart.data.datasets[1].data = padTo(n, r);
      signalChart.data.datasets[2].data = padTo(n, hr);
      signalChart.update();
    }
  }catch(e){
    console.error(e);
    statusText.innerText = 'Network or processing error';
  }
}

function drawGuide(){
  const octx = overlay.getContext('2d');
  octx.clearRect(0,0,overlay.width, overlay.height);
  octx.strokeStyle = 'rgba(255,255,255,0.3)';
  octx.lineWidth = 2;
  const w = overlay.width * 0.5;
  const h = overlay.height * 0.45;
  const x = (overlay.width - w)/2;
  const y = (overlay.height - h)/6;
  octx.strokeRect(x,y,w,h);
  octx.font = '14px sans-serif';
  octx.fillStyle = 'rgba(255,255,255,0.6)';
  octx.fillText('Place your face inside the box', x+8, y-8);
}

function showAlert(alert){
  alertBox.innerText = alert.type === 'spike' ? `Sudden spike: +${Math.round(alert.delta)} bpm` : `Sudden fall: ${Math.round(alert.delta)} bpm`;
  alertBox.classList.remove('hidden');
  alertBox.classList.add('pulse');
}
function hideAlert(){
  alertBox.classList.add('hidden');
  alertBox.classList.remove('pulse');
}

function stopAll(){
  if(captureInterval) clearInterval(captureInterval);
  if(stream){
    stream.getTracks().forEach(t=>t.stop());
  }
  document.getElementById('monitor').classList.add('hidden');
  document.getElementById('welcome').classList.remove('hidden');
  startBtn.disabled = false;
  statusText.innerText = 'Stopped';
}

// Initialize chart on load
initChart();
