const $ = (id) => document.getElementById(id);
const fileInput = $('fileInput');
const generateBtn = $('generateBtn');
const dropzone = $('dropzone');
let selectedFiles = [];
let selectedObjectUrls = [];
let activeJobId = null;
let coreReady = false;
let previewReady = false;
let isGenerating = false;
let pollHandle = null;
let renderer = null;
let resizeObserver = null;
let reconnectTimer = null;
let threeModulesPromise = null;

function setApiState(text, healthy = true) {
  $('apiState').textContent = text;
  document.querySelector('.top-meta .live-dot').style.background = healthy ? '#c9f35a' : '#ff6b6b';
}

function updateGenerateButton() {
  generateBtn.disabled = !selectedFiles.length || !(coreReady || previewReady) || isGenerating;
}

async function loadCore() {
  const response = await fetch('/api/core', { cache: 'no-store' });
  if (!response.ok) throw new Error(`OMNIMESH API вернул HTTP ${response.status}.`);
  const core = await response.json();
  coreReady = Boolean(core.ready);
  previewReady = Boolean(core.preview && core.preview.available);
  const usable = core.ready || previewReady;
  $('coreState').textContent = core.ready ? 'READY' : (previewReady ? 'PREVIEW MODE' : core.state.replaceAll('_', ' ').toUpperCase());
  $('coreState').className = `state ${usable ? 'ready' : 'missing'}`;
  $('coreMessage').textContent = core.message;
  $('coreDevice').textContent = core.device || 'Не определено';
  $('engineNotice').textContent = core.ready
    ? `OMNIMESH Core готова. Устройство: ${core.device}. Генерация будет выполнена одной нейросетью.`
    : (previewReady
      ? 'Нейросеть OMNIMESH Core ещё не обучена. Работает Relief Preview: эвристический объёмный рельеф по силуэту фото (не нейросеть, обратная сторона не восстанавливается).'
      : 'Сайт подключён. Собственная нейросеть ещё не обучена или её checkpoint не установлен, preview-режим недоступен.');
  updateGenerateButton();
}

function scheduleApiReconnect() {
  if (reconnectTimer) return;
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    checkApiConnection();
  }, 2500);
}

async function checkApiConnection() {
  try {
    const response = await fetch('/api/health', { cache: 'no-store' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const health = await response.json();
    if (health.service !== 'OMNIMESH' || health.status !== 'ok') {
      throw new Error('Ответил неизвестный локальный сервис.');
    }
    setApiState('API ПОДКЛЮЧЁН');
    await loadCore();
  } catch (error) {
    coreReady = false;
    previewReady = false;
    setApiState('API НЕДОСТУПЕН', false);
    $('coreState').textContent = 'BACKEND OFFLINE';
    $('coreState').className = 'state blocked';
    $('coreMessage').textContent = 'Локальный backend пока не отвечает.';
    $('engineNotice').textContent = 'Подключение к OMNIMESH восстанавливается автоматически. Проверь, что Start.bat не закрылся с ошибкой.';
    updateGenerateButton();
    scheduleApiReconnect();
  }
}

function clearPreviews() {
  for (const url of selectedObjectUrls) URL.revokeObjectURL(url);
  selectedObjectUrls = [];
  $('previewGrid').innerHTML = '';
  $('previewGrid').hidden = true;
}

function setFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  if (files.length > 4) {
    alert('Можно загрузить не больше четырёх ракурсов одного объекта.');
    return;
  }
  const allowed = ['image/png', 'image/jpeg', 'image/webp'];
  for (const file of files) {
    if (!allowed.includes(file.type)) {
      alert('Выберите изображения PNG, JPG или WEBP.');
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      alert(`Файл ${file.name} превышает 20 МБ.`);
      return;
    }
  }
  selectedFiles = files;
  clearPreviews();
  const grid = $('previewGrid');
  grid.hidden = false;
  const anglePresets = [
    ['0,0', 'Спереди'], ['45,0', 'Спереди / справа'], ['90,0', 'Справа'],
    ['135,0', 'Сзади / справа'], ['180,0', 'Сзади'], ['225,0', 'Сзади / слева'],
    ['270,0', 'Слева'], ['315,0', 'Спереди / слева'], ['0,35', 'Сверху'], ['0,-25', 'Снизу'],
  ];
  files.forEach((file, index) => {
    const url = URL.createObjectURL(file);
    selectedObjectUrls.push(url);
    const card = document.createElement('div');
    card.className = 'preview-card';
    const image = document.createElement('img');
    image.src = url;
    image.alt = `Ракурс ${index + 1}`;
    const caption = document.createElement('span');
    caption.textContent = `${index + 1}. ${file.name}`;
    const viewLabel = document.createElement('label');
    viewLabel.className = 'view-angle-label';
    viewLabel.textContent = 'Ракурс камеры';
    const viewSelect = document.createElement('select');
    viewSelect.className = 'view-angle';
    viewSelect.setAttribute('aria-label', `Ракурс камеры для фото ${index + 1}`);
    const unknownOption = document.createElement('option');
    unknownOption.value = '';
    unknownOption.textContent = 'Не знаю / не указано';
    unknownOption.selected = true;
    viewSelect.append(unknownOption);
    anglePresets.forEach(([value, label]) => {
      const option = document.createElement('option');
      option.value = value;
      option.textContent = label;
      viewSelect.append(option);
    });
    viewLabel.append(viewSelect);
    card.append(image, caption, viewLabel);
    grid.append(card);
  });
  dropzone.classList.add('has-image');
  $('dropTitle').textContent = `${files.length} ${files.length === 1 ? 'фото выбрано' : 'ракурса выбрано'}`;
  $('dropSubtitle').textContent = `${(files.reduce((sum, f) => sum + f.size, 0) / 1024 / 1024).toFixed(2)} MB всего`;
  $('uploadWarnings').hidden = true;
  $('uploadWarnings').textContent = '';
  updateGenerateButton();
}

fileInput.addEventListener('change', () => setFiles(fileInput.files));
for (const eventName of ['dragenter', 'dragover']) dropzone.addEventListener(eventName, (event) => { event.preventDefault(); dropzone.classList.add('drag'); });
for (const eventName of ['dragleave', 'drop']) dropzone.addEventListener(eventName, (event) => { event.preventDefault(); dropzone.classList.remove('drag'); });
dropzone.addEventListener('drop', (event) => setFiles(event.dataTransfer?.files));

function showResults(job) {
  const list = $('resultList');
  list.innerHTML = '';
  const result = (job.results || []).at(-1);
  const chip = document.createElement('span');
  chip.className = `result-chip ${result?.status || job.status}`;
  const isPreview = result?.model_id === 'omnim-relief-preview' || job.profile === 'omnim_relief_preview';
  const engineName = isPreview ? 'Relief Preview (эвристика)' : 'OMNIMESH Core';
  chip.textContent = result?.status === 'success' ? `${engineName} · 3D-модель создана` : `${engineName} · генерация`;
  list.append(chip);
}

async function pollJob(jobId) {
  try {
    const response = await fetch(`/api/jobs/${jobId}`);
    if (!response.ok) throw new Error('Не удалось получить статус генерации.');
    const job = await response.json();
    $('jobStatus').textContent = job.status.toUpperCase();
    $('progressBar').style.width = `${job.progress}%`;
    $('progressValue').textContent = `${job.progress}%`;
    $('progressMessage').textContent = job.message;
    showResults(job);
    if (job.status === 'completed') {
      clearInterval(pollHandle);
      activeJobId = job.id;
      $('studio').hidden = false;
      $('feedbackPanel').hidden = false;
      $('downloadBtn').href = job.final_path;
      const reportResponse = await fetch(`/api/jobs/${job.id}/report`);
      $('reportText').textContent = reportResponse.ok ? JSON.stringify(await reportResponse.json(), null, 2) : 'Отчёт недоступен.';
      await load3D(job.final_path);
      $('studio').scrollIntoView({ behavior: 'smooth', block: 'start' });
      isGenerating = false;
      updateGenerateButton();
    } else if (job.status === 'failed') {
      clearInterval(pollHandle);
      $('jobError').hidden = false;
      $('jobError').textContent = job.error || 'OMNIMESH Core не смогла завершить генерацию.';
      isGenerating = false;
      updateGenerateButton();
    }
  } catch (error) {
    if (pollHandle) clearInterval(pollHandle);
    $('jobError').hidden = false;
    $('jobError').textContent = error.message;
    isGenerating = false;
    updateGenerateButton();
  }
}

generateBtn.addEventListener('click', async () => {
  if (!selectedFiles.length || !(coreReady || previewReady)) return;
  isGenerating = true;
  updateGenerateButton();
  generateBtn.textContent = 'Запуск…';
  $('jobPanel').hidden = false;
  $('studio').hidden = true;
  $('jobError').hidden = true;
  $('progressBar').style.width = '0%';
  $('resultList').innerHTML = '';
  const form = new FormData();
  selectedFiles.forEach((selectedFile) => form.append('files', selectedFile));
  const cameraAngles = Array.from(document.querySelectorAll('.view-angle')).map((select) =>
    select.value ? select.value.split(',').map((part) => Number(part)) : null
  );
  form.append('view_angles', JSON.stringify(cameraAngles));
  try {
    const response = await fetch('/api/jobs', { method: 'POST', body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Не удалось запустить OMNIMESH Core.');
    $('jobTitle').textContent = `OMNIMESH Core · ${data.input_views || selectedFiles.length} ракурс(а)`;
    $('jobStatus').textContent = 'В ОЧЕРЕДИ';
    $('progressMessage').textContent = 'Запуск единой нейросети';
    if (data.image_warnings?.length) {
      $('uploadWarnings').hidden = false;
      $('uploadWarnings').textContent = data.image_warnings.flatMap(item => item.warnings.map(w => `Фото ${item.image_index}: ${w}`)).join('\n');
    } else {
      $('uploadWarnings').hidden = true;
    }
    pollHandle = setInterval(() => pollJob(data.job_id), 1800);
    await pollJob(data.job_id);
  } catch (error) {
    $('jobError').hidden = false;
    $('jobError').textContent = error.message;
    isGenerating = false;
    updateGenerateButton();
  } finally {
    generateBtn.innerHTML = 'Создать 3D <span>↗</span>';
  }
});

function getThreeModules() {
  if (!threeModulesPromise) {
    threeModulesPromise = Promise.all([
      import('three'),
      import('three/addons/controls/OrbitControls.js'),
      import('three/addons/loaders/GLTFLoader.js'),
    ]).then(([THREE, controlsModule, loaderModule]) => ({
      THREE,
      OrbitControls: controlsModule.OrbitControls,
      GLTFLoader: loaderModule.GLTFLoader,
    }));
  }
  return threeModulesPromise;
}

async function load3D(url) {
  // Load the optional 3D viewer libraries only when a model actually exists.
  // The main site and API status remain usable if an external CDN is unavailable.
  const { THREE, OrbitControls, GLTFLoader } = await getThreeModules();
  const canvas = $('viewer');
  const placeholder = $('viewerPlaceholder');
  if (!renderer) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x080808);
    const camera = new THREE.PerspectiveCamera(42, 1, 0.01, 1000);
    camera.position.set(2.6, 1.8, 2.6);
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    scene.add(new THREE.HemisphereLight(0xffffff, 0x343434, 2.0));
    const key = new THREE.DirectionalLight(0xffffff, 3.0); key.position.set(4, 6, 5); scene.add(key);
    const fill = new THREE.DirectionalLight(0xffffff, 1.1); fill.position.set(-4, 1, -3); scene.add(fill);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    const grid = new THREE.GridHelper(8, 32, 0x292929, 0x171717); grid.position.y = -1.05; scene.add(grid);
    const resize = () => {
      const width = canvas.clientWidth || 1;
      const height = canvas.clientHeight || 1;
      renderer.setSize(width, height, false);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
    };
    resizeObserver = new ResizeObserver(resize); resizeObserver.observe(canvas.parentElement); resize();
    const animate = () => { requestAnimationFrame(animate); controls.update(); renderer.render(scene, camera); };
    animate();
    renderer.userData = { scene, camera, controls };
  }
  const { scene, camera, controls } = renderer.userData;
  const old = scene.getObjectByName('OMNIMESH-model');
  if (old) scene.remove(old);
  placeholder.hidden = false;
  placeholder.textContent = 'Загрузка 3D-модели…';
  try {
    const gltf = await new GLTFLoader().loadAsync(url);
    const model = gltf.scene;
    model.name = 'OMNIMESH-model';
    const box = new THREE.Box3().setFromObject(model);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    model.position.sub(center);
    const maxDim = Math.max(size.x, size.y, size.z) || 1;
    model.scale.setScalar(2.0 / maxDim);
    scene.add(model);
    camera.position.set(2.8, 1.8, 2.8);
    controls.target.set(0, 0, 0);
    controls.update();
    placeholder.hidden = true;
  } catch (error) {
    placeholder.textContent = `Не удалось показать модель: ${error.message}`;
  }
}

checkApiConnection();


for (const button of document.querySelectorAll('.feedback-button')) {
  button.addEventListener('click', async () => {
    if (!activeJobId) return;
    const rating = Number(button.dataset.rating || 1);
    $('feedbackStatus').textContent = 'Сохраняем оценку…';
    try {
      const response = await fetch(`/api/jobs/${activeJobId}/feedback`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          rating,
          note: '',
          training_consent: $('trainingConsent').checked,
        }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Не удалось сохранить оценку.');
      $('feedbackStatus').textContent = data.message;
      for (const item of document.querySelectorAll('.feedback-button')) item.disabled = true;
    } catch (error) {
      $('feedbackStatus').textContent = error.message;
    }
  });
}
