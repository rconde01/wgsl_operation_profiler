// WebGPU WGSL Operations Profiler Engine

let device = null;
let hasF16 = false;
let results = [];
let sortCol = 'time';
let sortAsc = true;
let activeFilters = new Set();

// --- Type toggles ---
const enabledTypes = new Set();

function initTypeToggles() {
  document.querySelectorAll('.type-btn').forEach(btn => {
    const typ = btn.dataset.type;
    enabledTypes.add(typ);
    btn.addEventListener('click', () => {
      btn.classList.toggle('active');
      if (enabledTypes.has(typ)) {
        enabledTypes.delete(typ);
      } else {
        enabledTypes.add(typ);
      }
      if (results.length > 0) renderTable();
    });
  });
}

function toggleAllTypes(on) {
  document.querySelectorAll('.type-btn').forEach(btn => {
    const typ = btn.dataset.type;
    if (on) {
      btn.classList.add('active');
      enabledTypes.add(typ);
    } else {
      btn.classList.remove('active');
      enabledTypes.delete(typ);
    }
  });
  if (results.length > 0) renderTable();
}

// Map every WGSL type string to its canonical toggle key
function typeToToggleKey(t) {
  // Direct matches (scalars, short-form vectors, matrices)
  if (['f32','f16','i32','u32',
       'vec2f','vec3f','vec4f','vec2i','vec3i','vec4i','vec2u','vec3u','vec4u',
       'mat2x2f','mat3x3f','mat4x4f'].includes(t)) return t;
  // Long-form f16 vectors: vec2<f16> -> vec2<f16>, etc.
  if (t.match(/^vec\d<f16>$/)) return t;
  return t;
}

const statusEl = document.getElementById('status');
const progressBar = document.getElementById('progress-bar');
const progressFill = document.getElementById('progress-fill');
const runBtn = document.getElementById('run-btn');
const filtersEl = document.getElementById('filters');
const resultCountEl = document.getElementById('result-count');
const resultsTable = document.getElementById('results-table');
const resultsBody = document.getElementById('results-body');

// Storage size info for each type
function storageSize(t) {
  if (t === 'bool') return 4;
  if (t === 'f16') return 2;
  if (t === 'f32' || t === 'i32' || t === 'u32') return 4;
  const vm = t.match(/vec(\d)/);
  if (vm) {
    const n = parseInt(vm[1]);
    const s = t.includes('f16') ? 2 : 4;
    // vec2 = 2*s with align 2*s, vec3 = 3*s with align 4*s, vec4 = 4*s with align 4*s
    return n <= 2 ? 2 * s : 4 * s;
  }
  if (t === 'mat2x2f') return 16;
  if (t === 'mat3x3f') return 48;
  if (t === 'mat4x4f') return 64;
  return 4;
}

function storageAlign(t) {
  if (t === 'f16') return 2;
  if (t === 'f32' || t === 'i32' || t === 'u32') return 4;
  const vm = t.match(/vec(\d)/);
  if (vm) {
    const n = parseInt(vm[1]);
    const s = t.includes('f16') ? 2 : 4;
    return (n <= 2 ? 2 : 4) * s;
  }
  if (t.startsWith('mat')) {
    // Column-major, alignment = alignment of column vector
    if (t === 'mat2x2f') return 8;
    if (t === 'mat3x3f') return 16;
    if (t === 'mat4x4f') return 16;
  }
  return 4;
}

async function initWebGPU() {
  if (!navigator.gpu) {
    statusEl.innerHTML = '<span class="error-msg">WebGPU is not supported in this browser. Try Chrome 113+ or Edge 113+.</span>';
    runBtn.disabled = true;
    return false;
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    statusEl.innerHTML = '<span class="error-msg">No WebGPU adapter found.</span>';
    runBtn.disabled = true;
    return false;
  }

  const features = [];
  hasF16 = adapter.features.has('shader-f16');
  if (hasF16) features.push('shader-f16');

  const hasTimestamp = adapter.features.has('timestamp-query');
  if (hasTimestamp) features.push('timestamp-query');

  device = await adapter.requestDevice({
    requiredFeatures: features,
  });

  statusEl.textContent = `GPU: ${(await adapter.requestAdapterInfo?.())?.device || 'Ready'}` +
    ` | f16: ${hasF16 ? 'yes' : 'no'} | timestamps: ${hasTimestamp ? 'yes' : 'no'}`;
  return true;
}

// --- Fragment pipeline helpers ---

function fragmentTextureType(texDesc) {
  const vd = texDesc.viewDimension || texDesc.dimension || '2d';
  if (texDesc.sampleType === 'depth') {
    return vd === 'cube' ? 'texture_depth_cube' : 'texture_depth_2d';
  }
  switch (vd) {
    case '3d':   return 'texture_3d<f32>';
    case 'cube': return 'texture_cube<f32>';
    default:     return 'texture_2d<f32>';
  }
}

function generateFragmentShader(opDef, typ, iterations) {
  const gen = opDef.gen(typ);

  let shader = '';

  // Resource declarations
  for (const tex of (gen.textures || [])) {
    shader += `@group(0) @binding(${tex.binding}) var tex: ${fragmentTextureType(tex)};\n`;
  }
  for (const samp of (gen.samplers || [])) {
    const sampType = samp.type === 'comparison' ? 'sampler_comparison' : 'sampler';
    shader += `@group(0) @binding(${samp.binding}) var samp: ${sampType};\n`;
  }

  // Vertex output struct
  shader += `\nstruct VertexOutput {\n`;
  shader += `  @builtin(position) position: vec4f,\n`;
  shader += `  @location(0) uv: vec2f,\n`;
  shader += `};\n\n`;

  // Vertex shader — fullscreen triangle (3 verts, no vertex buffer)
  shader += `@vertex\n`;
  shader += `fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {\n`;
  shader += `  var pos = array<vec2f, 3>(\n`;
  shader += `    vec2f(-1.0, -1.0),\n`;
  shader += `    vec2f(3.0, -1.0),\n`;
  shader += `    vec2f(-1.0, 3.0)\n`;
  shader += `  );\n`;
  shader += `  var out: VertexOutput;\n`;
  shader += `  out.position = vec4f(pos[vi], 0.0, 1.0);\n`;
  shader += `  out.uv = (pos[vi] + 1.0) * 0.5;\n`;
  shader += `  return out;\n`;
  shader += `}\n\n`;

  // Fragment shader — operation loop with UV-based dependency chain
  shader += `@fragment\n`;
  shader += `fn fs_main(@location(0) uv: vec2f) -> @location(0) vec4f {\n`;
  shader += `  var coord = uv;\n`;
  if (gen.extraDecl) shader += `  ${gen.extraDecl}\n`;
  shader += `  var result: vec4f;\n`;
  shader += `  for (var i = 0u; i < ${iterations}u; i = i + 1u) {\n`;
  shader += `    ${gen.body}\n`;
  // Feed result back into coord to create a data dependency chain
  shader += `    coord = fract(coord + result.xy * 0.001);\n`;
  shader += `  }\n`;
  shader += `  return result;\n`;
  shader += `}\n`;

  return shader;
}

function fillTexture(device, texture, format, size) {
  const [width, height, depthOrLayers] = size;
  const layers = depthOrLayers || 1;

  const bppMap = { 'rgba8unorm': 4, 'rgba16float': 8, 'rgba32float': 16, 'r32float': 4, 'rg32float': 8, 'depth32float': 4 };
  const bpp = bppMap[format] || 4;
  const bytesPerRow = Math.ceil(width * bpp / 256) * 256;
  const bufSize = bytesPerRow * height;

  for (let layer = 0; layer < layers; layer++) {
    let data;

    if (format === 'rgba8unorm') {
      data = new Uint8Array(bufSize);
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const i = y * bytesPerRow + x * 4;
          data[i]     = ((x * 7 + y * 13 + layer * 3) & 0xFF) | 1;
          data[i + 1] = ((x * 13 + y * 7 + layer * 5) & 0xFF) | 1;
          data[i + 2] = ((x * 3 + y * 17 + layer * 7) & 0xFF) | 1;
          data[i + 3] = 255;
        }
      }
    } else if (format === 'rgba16float') {
      data = new Uint16Array(bufSize / 2);
      const stride = bytesPerRow / 2;
      const f16Vals = [0x3400, 0x3600, 0x3800, 0x3A00]; // ~0.25..0.625
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const i = y * stride + x * 4;
          data[i]     = f16Vals[(x + layer) & 3];
          data[i + 1] = f16Vals[(y + layer) & 3];
          data[i + 2] = f16Vals[(x + y + layer) & 3];
          data[i + 3] = 0x3C00; // 1.0h
        }
      }
    } else {
      // float32 formats: rgba32float, r32float, rg32float, depth32float
      const compMap = { 'rgba32float': 4, 'r32float': 1, 'rg32float': 2, 'depth32float': 1 };
      const components = compMap[format] || 4;
      data = new Float32Array(bufSize / 4);
      const stride = bytesPerRow / 4;
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const base = y * stride + x * components;
          for (let c = 0; c < components; c++) {
            data[base + c] = ((x * 7 + y * 13 + layer * 3 + c * 17) % 200 + 50) / 255.0;
          }
        }
      }
    }

    device.queue.writeTexture(
      { texture, origin: { x: 0, y: 0, z: layer } },
      data,
      { bytesPerRow, rowsPerImage: height },
      { width, height, depthOrArrayLayers: 1 }
    );
  }
}

async function benchmarkFragmentOp(opDef, typ, iterations, renderSize, numRuns) {
  const gen = opDef.gen(typ);

  let shaderCode;
  try {
    shaderCode = generateFragmentShader(opDef, typ, iterations);
  } catch (e) {
    return null;
  }

  let shaderModule;
  try {
    shaderModule = device.createShaderModule({ code: shaderCode });
    const info = await shaderModule.getCompilationInfo();
    if (info.messages.some(m => m.type === 'error')) return null;
  } catch (e) {
    return null;
  }

  // Offscreen render target
  const renderTarget = device.createTexture({
    size: [renderSize, renderSize],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });

  // Create textures from descriptors
  const gpuTextures = [];
  for (const texDesc of (gen.textures || [])) {
    const tex = device.createTexture({
      size: texDesc.size,
      format: texDesc.format,
      dimension: texDesc.dimension || '2d',
      usage: (texDesc.usage != null) ? texDesc.usage
        : (GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST),
    });
    fillTexture(device, tex, texDesc.format, texDesc.size);
    gpuTextures.push({
      resource: tex,
      view: tex.createView({ dimension: texDesc.viewDimension || texDesc.dimension || '2d' }),
      binding: texDesc.binding,
    });
  }

  // Create samplers
  const gpuSamplers = [];
  for (const sampDesc of (gen.samplers || [])) {
    gpuSamplers.push({
      resource: device.createSampler(sampDesc.descriptor || {}),
      binding: sampDesc.binding,
    });
  }

  // Render pipeline
  let pipeline;
  try {
    pipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: shaderModule, entryPoint: 'vs_main' },
      fragment: {
        module: shaderModule,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba8unorm' }],
      },
      primitive: { topology: 'triangle-list' },
    });
  } catch (e) {
    renderTarget.destroy();
    gpuTextures.forEach(t => t.resource.destroy());
    return null;
  }

  // Bind group (skip if shader has no resource bindings)
  const entries = [];
  for (const t of gpuTextures) entries.push({ binding: t.binding, resource: t.view });
  for (const s of gpuSamplers) entries.push({ binding: s.binding, resource: s.resource });

  let bindGroup = null;
  if (entries.length > 0) {
    bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries,
    });
  }

  const renderTargetView = renderTarget.createView();

  // Warmup
  {
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: renderTargetView, loadOp: 'clear', storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    pass.setPipeline(pipeline);
    if (bindGroup) pass.setBindGroup(0, bindGroup);
    pass.draw(3);
    pass.end();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
  }

  // Timed runs
  let sum = 0, sumSq = 0;
  for (let r = 0; r < numRuns; r++) {
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: renderTargetView, loadOp: 'clear', storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    pass.setPipeline(pipeline);
    if (bindGroup) pass.setBindGroup(0, bindGroup);
    pass.draw(3);
    pass.end();

    const t0 = performance.now();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    const t1 = performance.now();

    const elapsed = t1 - t0;
    sum += elapsed;
    sumSq += elapsed * elapsed;
  }

  // Cleanup
  renderTarget.destroy();
  gpuTextures.forEach(t => t.resource.destroy());

  const avgTime = sum / numRuns;
  const variance = (sumSq / numRuns) - (avgTime * avgTime);
  const stddev = Math.sqrt(Math.max(0, variance));
  const totalOps = renderSize * renderSize * iterations;
  const opsPerSec = totalOps / (avgTime / 1000);

  const displayType = gen.labelType || typ;

  return {
    op: opDef.name,
    type: displayType,
    rawType: typ,
    category: opDef.category,
    pipeline: 'fragment',
    time: avgTime,
    stddev,
    opsPerSec,
    totalOps,
  };
}

function generateShader(opDef, typ, iterations) {
  const gen = opDef.gen(typ);
  const storageType = gen.storageType;
  const aType = gen.aType || storageType;
  const bType = gen.bType || aType;
  const needsF16 = [storageType, aType, bType, typ].some(t => t && t.includes('f16'));

  let shader = '';
  if (needsF16) shader += 'enable f16;\n\n';

  // Use the actual storage type for the buffer
  shader += `@group(0) @binding(0) var<storage, read_write> output: array<${storageType}>;\n\n`;

  shader += `@compute @workgroup_size(64)\n`;
  shader += `fn main(@builtin(global_invocation_id) gid: vec3u) {\n`;
  shader += `  let idx = gid.x;\n`;

  // Initialize from thread ID so values aren't compile-time constants.
  // Use idx+3 and idx+2 to avoid zero (div-by-zero) while varying per-thread.
  const aScalar = scalarOf(aType);
  const bScalar = scalarOf(bType);
  const aInit = aScalar === 'f32' ? 'f32(idx + 3u)' : aScalar === 'f16' ? 'f16(idx + 3u)' : aScalar === 'u32' ? '(idx + 3u)' : 'i32(idx + 3u)';
  const bInit = bScalar === 'f32' ? 'f32(idx + 2u)' : bScalar === 'f16' ? 'f16(idx + 2u)' : bScalar === 'u32' ? '(idx + 2u)' : 'i32(idx + 2u)';
  shader += `  var a: ${aType} = ${isVec(aType) ? `${aType}(${aInit})` : isMat(aType) ? constructVal(3, aType) : aInit};\n`;
  shader += `  var b: ${bType} = ${isVec(bType) ? `${bType}(${bInit})` : isMat(bType) ? constructVal(2, bType) : bInit};\n`;

  if (gen.extraDecl) shader += `  ${gen.extraDecl}\n`;

  shader += `  var result: ${storageType};\n`;
  shader += `  for (var i = 0u; i < ${iterations}u; i = i + 1u) {\n`;
  shader += `    ${gen.body}\n`;
  // Feed result back into inputs to create a data dependency chain
  // that prevents the compiler from hoisting, constant-folding, or
  // collapsing the loop.
  if (storageType === aType) {
    // Direct feedback: result type matches input type
    shader += `    a = result;\n`;
  } else if (isVec(aType) && !isVec(storageType) && !isMat(storageType)) {
    // Result is scalar, input is vector: splat scalar back into vector
    const sc = scalarOf(aType);
    const castResult = (sc === scalarOf(storageType)) ? 'result' : `${sc}(result)`;
    shader += `    a = ${aType}(${castResult});\n`;
  } else if (isMat(aType) && !isMat(storageType)) {
    // Result is scalar, input is matrix (e.g. determinant):
    // perturb a[0][0] to create data dependency without rebuilding the matrix
    const sc = scalarOf(aType);
    const castResult = (sc === scalarOf(storageType)) ? 'result' : `${sc}(result)`;
    shader += `    a[0][0] = ${castResult};\n`;
  } else {
    // Fallback: reinterpret via construction
    shader += `    a = ${aType}(result);\n`;
  }
  shader += `  }\n`;
  shader += `  output[idx] = result;\n`;
  shader += `}\n`;

  return shader;
}

async function benchmarkOp(opDef, typ, iterations, workgroupCount, numRuns) {
  const gen = opDef.gen(typ);
  const storageType = gen.storageType;
  const threadCount = workgroupCount * 64;
  const elemSize = storageSize(storageType);
  const bufferSize = Math.max(threadCount * elemSize, 4);

  let shaderCode;
  try {
    shaderCode = generateShader(opDef, typ, iterations);
  } catch (e) {
    return null;
  }

  let shaderModule;
  try {
    shaderModule = device.createShaderModule({ code: shaderCode });
    const info = await shaderModule.getCompilationInfo();
    const hasError = info.messages.some(m => m.type === 'error');
    if (hasError) return null;
  } catch (e) {
    return null;
  }

  const outputBuffer = device.createBuffer({
    size: bufferSize,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });

  let pipeline;
  try {
    pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: shaderModule, entryPoint: 'main' },
    });
  } catch (e) {
    outputBuffer.destroy();
    return null;
  }

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: outputBuffer } }],
  });

  // Warmup run
  {
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(workgroupCount);
    pass.end();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
  }

  // Fixed number of timed runs
  let sum = 0;
  let sumSq = 0;

  for (let r = 0; r < numRuns; r++) {
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(workgroupCount);
    pass.end();

    const t0 = performance.now();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    const t1 = performance.now();

    const elapsed = t1 - t0;
    sum += elapsed;
    sumSq += elapsed * elapsed;
  }

  outputBuffer.destroy();

  const avgTime = sum / numRuns;
  const variance = (sumSq / numRuns) - (avgTime * avgTime);
  const stddev = Math.sqrt(Math.max(0, variance));
  const totalOps = threadCount * iterations;
  const opsPerSec = totalOps / (avgTime / 1000);

  const displayType = gen.labelType || typ;

  return {
    op: opDef.name,
    type: displayType,
    rawType: typ,
    category: opDef.category,
    pipeline: 'compute',
    time: avgTime,
    stddev,
    opsPerSec,
    totalOps,
  };
}

function expandOps() {
  const expanded = [];
  for (const opDef of OP_DEFS) {
    for (const typ of opDef.types) {
      if (typ.includes('f16') && !hasF16) continue;
      const key = typeToToggleKey(typ);
      if (!enabledTypes.has(key)) continue;
      expanded.push({ opDef, typ });
    }
  }
  return expanded;
}

async function runBenchmark() {
  runBtn.disabled = true;
  results = [];
  resultsBody.innerHTML = '';
  resultsTable.style.display = 'none';
  filtersEl.innerHTML = '';
  resultCountEl.textContent = '';

  if (!device) {
    const ok = await initWebGPU();
    if (!ok) { runBtn.disabled = false; return; }
  }

  const iterations = parseInt(document.getElementById('iterations').value);
  const numRuns = parseInt(document.getElementById('runs').value);
  const workgroupCount = parseInt(document.getElementById('workgroups').value);
  const renderSize = parseInt(document.getElementById('render-size').value);
  const ops = expandOps();
  const total = ops.length;

  statusEl.textContent = `Running 0 / ${total} benchmarks...`;
  progressBar.style.display = 'block';
  progressFill.style.width = '0%';

  let completed = 0;
  for (const { opDef, typ } of ops) {
    try {
      const gen = opDef.gen(typ);
      const result = gen.pipeline === 'fragment'
        ? await benchmarkFragmentOp(opDef, typ, iterations, renderSize, numRuns)
        : await benchmarkOp(opDef, typ, iterations, workgroupCount, numRuns);
      if (result) results.push(result);
    } catch (e) {
      // Skip failed benchmarks silently
    }
    completed++;
    const pct = (completed / total * 100).toFixed(0);
    progressFill.style.width = pct + '%';
    statusEl.textContent = `Running ${completed} / ${total} benchmarks...`;

    // Yield to keep UI responsive
    if (completed % 5 === 0) await new Promise(r => setTimeout(r, 0));
  }

  progressBar.style.display = 'none';
  statusEl.textContent = `Done! ${results.length} operations benchmarked. (${total - results.length} skipped)`;

  sortCol = 'time';
  sortAsc = true;
  activeFilters.clear();
  buildFilters();
  renderTable();
  runBtn.disabled = false;
}

function buildFilters() {
  const categories = [...new Set(results.map(r => r.category))].sort();
  filtersEl.innerHTML = '';
  const allBtn = document.createElement('button');
  allBtn.className = 'filter-btn active';
  allBtn.textContent = 'All';
  allBtn.onclick = () => {
    activeFilters.clear();
    document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
    allBtn.classList.add('active');
    renderTable();
  };
  filtersEl.appendChild(allBtn);

  for (const cat of categories) {
    const btn = document.createElement('button');
    btn.className = 'filter-btn';
    btn.textContent = cat;
    btn.onclick = () => {
      if (activeFilters.has(cat)) {
        activeFilters.delete(cat);
        btn.classList.remove('active');
      } else {
        activeFilters.add(cat);
        btn.classList.add('active');
      }
      // Deactivate "All" if specific filters are active
      if (activeFilters.size > 0) {
        allBtn.classList.remove('active');
      } else {
        allBtn.classList.add('active');
      }
      renderTable();
    };
    filtersEl.appendChild(btn);
  }
}

function getFilteredResults() {
  let filtered = results.filter(r => enabledTypes.has(typeToToggleKey(r.rawType)));
  if (activeFilters.size > 0) {
    filtered = filtered.filter(r => activeFilters.has(r.category));
  }
  filtered = [...filtered];
  filtered.sort((a, b) => {
    let va = a[sortCol], vb = b[sortCol];
    if (typeof va === 'string') {
      va = va.toLowerCase(); vb = vb.toLowerCase();
    }
    if (va < vb) return sortAsc ? -1 : 1;
    if (va > vb) return sortAsc ? 1 : -1;
    return 0;
  });
  return filtered;
}

function renderTable() {
  const filtered = getFilteredResults();
  resultsTable.style.display = 'table';
  resultCountEl.textContent = `Showing ${filtered.length} of ${results.length} results`;

  const maxTime = Math.max(...filtered.map(r => r.time), 0.001);

  resultsBody.innerHTML = '';
  for (let i = 0; i < filtered.length; i++) {
    const r = filtered[i];
    const tr = document.createElement('tr');
    const pct = (r.time / maxTime * 100).toFixed(1);
    const hue = (1 - r.time / maxTime) * 120; // green=fast, red=slow
    const gops = (r.opsPerSec / 1e9).toFixed(2);

    tr.innerHTML = `
      <td class="rank">${i + 1}</td>
      <td class="op-name">${escHtml(r.op)}</td>
      <td class="op-type">${escHtml(r.type)}</td>
      <td><span class="category cat-${r.category}">${r.category}</span></td>
      <td><span class="pipeline pipeline-${r.pipeline || 'compute'}">${r.pipeline || 'compute'}</span></td>
      <td class="speed-val">${r.time.toFixed(3)}</td>
      <td class="speed-val sem-val">${r.stddev.toFixed(3)} (${(r.time > 0 ? r.stddev / r.time * 100 : 0).toFixed(1)}%)</td>
      <td class="bar-cell">
        <div class="bar-bg">
          <div class="bar-fg" style="width:${pct}%; background:hsl(${hue},60%,45%)"></div>
          <span class="bar-label">${pct}%</span>
        </div>
      </td>
      <td class="speed-val">${gops}</td>
    `;
    resultsBody.appendChild(tr);
  }

  // Update sort arrows
  document.querySelectorAll('th').forEach(th => {
    const col = th.dataset.col;
    const arrow = th.querySelector('.sort-arrow');
    if (arrow) {
      arrow.textContent = col === sortCol ? (sortAsc ? '\u25B2' : '\u25BC') : '';
    }
  });
}

function escHtml(s) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

// Column sorting
document.querySelectorAll('th[data-col]').forEach(th => {
  th.addEventListener('click', () => {
    const col = th.dataset.col;
    if (col === 'bar') return; // not sortable directly
    if (sortCol === col) {
      sortAsc = !sortAsc;
    } else {
      sortCol = col;
      sortAsc = col === 'time'; // default ascending for time, descending for ops
    }
    renderTable();
  });
});

// Auto-init
initTypeToggles();
initWebGPU();
