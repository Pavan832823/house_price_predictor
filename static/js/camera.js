/**
 * static/js/camera.js — WebRTC Live Capture
 */
window.capturedData = null;
let _stream = null;

async function startCam() {
  const video = document.getElementById('cam-video');
  const ph    = document.getElementById('cam-placeholder');
  try {
    _stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false
    });
    video.srcObject = _stream;
    video.classList.remove('hidden');
    ph.classList.add('hidden');
    document.getElementById('cam-start').classList.add('hidden');
    document.getElementById('cam-capture').classList.remove('hidden');
  } catch(err) {
    alert('Camera access denied: ' + err.message);
  }
}

function snapCam() {
  const video  = document.getElementById('cam-video');
  const canvas = document.getElementById('cam-canvas');
  const snap   = document.getElementById('cam-snap');

  canvas.width  = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  window.capturedData = canvas.toDataURL('image/jpeg', 0.93);

  snap.src = window.capturedData;
  snap.classList.remove('hidden');
  video.classList.add('hidden');
  document.getElementById('cam-capture').classList.add('hidden');
  document.getElementById('cam-retake').classList.remove('hidden');
  document.getElementById('btn-cam').classList.remove('hidden');

  if (_stream) { _stream.getTracks().forEach(t => t.stop()); _stream = null; }
}

function retakeCam() {
  window.capturedData = null;
  document.getElementById('cam-snap').classList.add('hidden');
  document.getElementById('cam-retake').classList.add('hidden');
  document.getElementById('btn-cam').classList.add('hidden');
  document.getElementById('cam-placeholder').classList.remove('hidden');
  document.getElementById('cam-start').classList.remove('hidden');
  document.getElementById('cam-capture').classList.add('hidden');
}
