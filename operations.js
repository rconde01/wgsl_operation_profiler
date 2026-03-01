// WGSL Operations Catalog
// Each entry defines: name, category, type(s), and the WGSL shader body.
// The shader body uses `a` and `b` as inputs and must assign to `result`.

const WGSL_TYPES = {
  scalar_float: ['f32', 'f16'],
  scalar_int: ['i32', 'u32'],
  scalar_all: ['f32', 'f16', 'i32', 'u32'],
  float_only: ['f32', 'f16'],
  vec_float: ['vec2f', 'vec3f', 'vec4f', 'vec2<f16>', 'vec3<f16>', 'vec4<f16>'],
  vec_int: ['vec2i', 'vec3i', 'vec4i', 'vec2u', 'vec3u', 'vec4u'],
  vec_all: ['vec2f', 'vec3f', 'vec4f', 'vec2i', 'vec3i', 'vec4i', 'vec2u', 'vec3u', 'vec4u',
            'vec2<f16>', 'vec3<f16>', 'vec4<f16>'],
  mat: ['mat2x2f', 'mat3x3f', 'mat4x4f'],
};

// Helper: map a type name to its base scalar type
function scalarOf(t) {
  if (t.includes('f16')) return 'f16';
  if (t.includes('f') || t.includes('float')) return 'f32';
  if (t.includes('u')) return 'u32';
  return 'i32';
}

function vecSize(t) {
  const m = t.match(/vec(\d)/);
  return m ? parseInt(m[1]) : 1;
}

function isVec(t) { return t.startsWith('vec'); }
function isMat(t) { return t.startsWith('mat'); }
function isFloat(t) { return t.includes('f') || t.includes('f16'); }
function isInt(t) { return t.includes('i32') || t.includes('u32'); }
function isSigned(t) { return t.includes('i32') && !t.includes('u'); }

// Returns WGSL literal for a value in the given type
function lit(val, typ) {
  const s = scalarOf(typ);
  const str = String(val);
  const hasDecimal = str.includes('.');
  if (s === 'f32') return hasDecimal ? str : `${str}.0`;
  if (s === 'f16') return hasDecimal ? `${str}h` : `${str}.0h`;
  if (s === 'u32') return `${Math.abs(Math.trunc(val))}u`;
  return `${Math.trunc(val)}`;
}

function constructVal(val, typ) {
  if (isMat(typ)) {
    // Diagonal matrix
    const sv = lit(val, typ);
    if (typ === 'mat2x2f') return `mat2x2f(${sv},0.0,0.0,${sv})`;
    if (typ === 'mat3x3f') return `mat3x3f(${sv},0.0,0.0,0.0,${sv},0.0,0.0,0.0,${sv})`;
    return `mat4x4f(${sv},0.0,0.0,0.0,0.0,${sv},0.0,0.0,0.0,0.0,${sv},0.0,0.0,0.0,0.0,${sv})`;
  }
  if (isVec(typ)) return `${typ}(${lit(val, typ)})`;
  return lit(val, typ);
}

// The result type for operations that return bool
function boolTypeFor(t) {
  if (!isVec(t)) return 'bool';
  const n = vecSize(t);
  return `vec${n}<bool>`;
}

// Convert bool result to the working type for storage
function boolToType(expr, typ) {
  if (!isVec(typ)) return `select(${constructVal(0, typ)}, ${constructVal(1, typ)}, ${expr})`;
  return `select(${constructVal(0, typ)}, ${constructVal(1, typ)}, ${expr})`;
}

// ---- Operation definitions ----
// Each op: { name, category, types: string[], gen: (type) => { storageType, body } }

const OP_DEFS = [];

function addOp(name, category, types, gen) {
  OP_DEFS.push({ name, category, types, gen });
}

// --- Arithmetic operators ---
const arithOps = [
  ['+', 'add'], ['-', 'sub'], ['*', 'mul'],
];
for (const [sym, label] of arithOps) {
  // Scalar + vector
  addOp(sym, 'arithmetic',
    [...WGSL_TYPES.scalar_all, ...WGSL_TYPES.vec_all],
    (t) => ({ storageType: t, body: `result = a ${sym} b;` })
  );
}

// Division (no integer div-by-zero)
addOp('/', 'arithmetic',
  [...WGSL_TYPES.scalar_all, ...WGSL_TYPES.vec_all],
  (t) => ({ storageType: t, body: `result = a / b;` })
);

// Modulo
addOp('%', 'arithmetic',
  [...WGSL_TYPES.scalar_all, ...WGSL_TYPES.vec_all],
  (t) => ({ storageType: t, body: `result = a % b;` })
);

// Negation (unary)
addOp('negate (-x)', 'arithmetic',
  ['f32', 'f16', 'i32', ...WGSL_TYPES.vec_float, 'vec2i', 'vec3i', 'vec4i'],
  (t) => ({ storageType: t, body: `result = -a;` })
);

// Matrix multiply
addOp('mat * mat', 'matrix', WGSL_TYPES.mat,
  (t) => ({ storageType: t, body: `result = a * b;` })
);

// Matrix * vector
addOp('mat * vec', 'matrix', ['mat2x2f', 'mat3x3f', 'mat4x4f'],
  (t) => {
    const n = t === 'mat2x2f' ? 2 : t === 'mat3x3f' ? 3 : 4;
    const vt = `vec${n}f`;
    return {
      storageType: vt,
      extraDecl: `var ma: ${t} = ${constructVal(2, t)};`,
      body: `result = ma * a;`,
      aType: vt,
    };
  }
);

// --- Bitwise operators ---
const bitwiseOps = [
  ['&', 'AND'], ['|', 'OR'], ['^', 'XOR'],
];
for (const [sym, label] of bitwiseOps) {
  addOp(sym, 'bitwise', [...WGSL_TYPES.scalar_int, ...WGSL_TYPES.vec_int],
    (t) => ({ storageType: t, body: `result = a ${sym} b;` })
  );
}
addOp('~', 'bitwise', [...WGSL_TYPES.scalar_int, ...WGSL_TYPES.vec_int],
  (t) => ({ storageType: t, body: `result = ~a;` })
);
addOp('<<', 'bitwise', [...WGSL_TYPES.scalar_int, ...WGSL_TYPES.vec_int],
  (t) => {
    // Shift amount must be u32 (scalar) or vecN<u32> (vector)
    const n = vecSize(t);
    const shiftExpr = isVec(t) ? `vec${n}u(2u)` : '2u';
    return { storageType: t, body: `result = a << ${shiftExpr};` };
  }
);
addOp('>>', 'bitwise', [...WGSL_TYPES.scalar_int, ...WGSL_TYPES.vec_int],
  (t) => {
    const n = vecSize(t);
    const shiftExpr = isVec(t) ? `vec${n}u(2u)` : '2u';
    return { storageType: t, body: `result = a >> ${shiftExpr};` };
  }
);

// --- Comparison operators ---
const cmpOps = [
  ['==', 'eq'], ['!=', 'neq'], ['<', 'lt'], ['>', 'gt'], ['<=', 'le'], ['>=', 'ge'],
];
for (const [sym, label] of cmpOps) {
  addOp(sym, 'comparison',
    [...WGSL_TYPES.scalar_all, ...WGSL_TYPES.vec_all],
    (t) => ({
      storageType: t,
      body: `result = select(${constructVal(0, t)}, ${constructVal(1, t)}, a ${sym} b);`,
    })
  );
}

// --- Math functions (float) ---
const mathUnary = [
  'abs', 'ceil', 'floor', 'round', 'trunc', 'fract',
  'sqrt', 'inverseSqrt', 'exp', 'exp2', 'log', 'log2',
  'sign', 'saturate',
];
for (const fn of mathUnary) {
  addOp(fn, 'math', [...WGSL_TYPES.float_only, ...WGSL_TYPES.vec_float],
    (t) => ({ storageType: t, body: `result = ${fn}(a);` })
  );
}

// abs also works on integers
addOp('abs', 'math', [...WGSL_TYPES.scalar_int, ...WGSL_TYPES.vec_int],
  (t) => ({ storageType: t, body: `result = abs(a);` })
);

const mathBinary = ['min', 'max', 'pow', 'step'];
for (const fn of mathBinary) {
  const types = (fn === 'pow' || fn === 'step')
    ? [...WGSL_TYPES.float_only, ...WGSL_TYPES.vec_float]
    : [...WGSL_TYPES.scalar_all, ...WGSL_TYPES.vec_all];
  addOp(fn, 'math', types,
    (t) => ({ storageType: t, body: `result = ${fn}(a, b);` })
  );
}

addOp('clamp', 'math', [...WGSL_TYPES.scalar_all, ...WGSL_TYPES.vec_all],
  (t) => ({
    storageType: t,
    body: `result = clamp(a, ${constructVal(0, t)}, ${constructVal(10, t)});`,
  })
);

addOp('mix', 'math', [...WGSL_TYPES.float_only, ...WGSL_TYPES.vec_float],
  (t) => ({
    storageType: t,
    body: `result = mix(a, b, ${constructVal(0.5, t)});`,
  })
);

addOp('smoothstep', 'math', [...WGSL_TYPES.float_only, ...WGSL_TYPES.vec_float],
  (t) => ({
    storageType: t,
    body: `result = smoothstep(${constructVal(0, t)}, ${constructVal(1, t)}, a);`,
  })
);

addOp('fma', 'math', [...WGSL_TYPES.float_only, ...WGSL_TYPES.vec_float],
  (t) => ({
    storageType: t,
    body: `result = fma(a, b, ${constructVal(1, t)});`,
  })
);

// --- Trig functions ---
// Domain-unrestricted trig functions (any input)
const trigUnrestricted = ['sin', 'cos', 'tan', 'atan', 'sinh', 'cosh', 'tanh', 'asinh', 'acosh'];
for (const fn of trigUnrestricted) {
  addOp(fn, 'trig', [...WGSL_TYPES.float_only, ...WGSL_TYPES.vec_float],
    (t) => ({ storageType: t, body: `result = ${fn}(a);` })
  );
}
// Domain-restricted: asin, acos need [-1, 1]; atanh needs (-1, 1)
const trigRestricted = ['asin', 'acos', 'atanh'];
for (const fn of trigRestricted) {
  addOp(fn, 'trig', [...WGSL_TYPES.float_only, ...WGSL_TYPES.vec_float],
    (t) => ({
      storageType: t,
      body: `result = ${fn}(clamp(a, ${constructVal(-0.9, t)}, ${constructVal(0.9, t)}));`,
    })
  );
}
addOp('atan2', 'trig', [...WGSL_TYPES.float_only, ...WGSL_TYPES.vec_float],
  (t) => ({ storageType: t, body: `result = atan2(a, b);` })
);

addOp('radians', 'trig', [...WGSL_TYPES.float_only, ...WGSL_TYPES.vec_float],
  (t) => ({ storageType: t, body: `result = radians(a);` })
);

addOp('degrees', 'trig', [...WGSL_TYPES.float_only, ...WGSL_TYPES.vec_float],
  (t) => ({ storageType: t, body: `result = degrees(a);` })
);

// --- Vector functions ---
addOp('dot', 'vector', ['vec2f', 'vec3f', 'vec4f', 'vec2<f16>', 'vec3<f16>', 'vec4<f16>',
                         'vec2i', 'vec3i', 'vec4i', 'vec2u', 'vec3u', 'vec4u'],
  (t) => {
    const s = scalarOf(t);
    const resultType = s === 'f16' ? 'f16' : (s === 'u32' ? 'u32' : (s === 'i32' ? 'i32' : 'f32'));
    return { storageType: resultType, body: `result = dot(a, b);`, aType: t, bType: t };
  }
);

addOp('cross', 'vector', ['vec3f', 'vec3<f16>'],
  (t) => ({ storageType: t, body: `result = cross(a, b);` })
);

addOp('length', 'vector', ['vec2f', 'vec3f', 'vec4f', 'vec2<f16>', 'vec3<f16>', 'vec4<f16>'],
  (t) => {
    const s = scalarOf(t);
    return { storageType: s, body: `result = length(a);`, aType: t };
  }
);

addOp('normalize', 'vector', ['vec2f', 'vec3f', 'vec4f', 'vec2<f16>', 'vec3<f16>', 'vec4<f16>'],
  (t) => ({ storageType: t, body: `result = normalize(a);` })
);

addOp('distance', 'vector', ['vec2f', 'vec3f', 'vec4f', 'vec2<f16>', 'vec3<f16>', 'vec4<f16>'],
  (t) => {
    const s = scalarOf(t);
    return { storageType: s, body: `result = distance(a, b);`, aType: t, bType: t };
  }
);

addOp('reflect', 'vector', ['vec2f', 'vec3f', 'vec4f', 'vec2<f16>', 'vec3<f16>', 'vec4<f16>'],
  (t) => ({ storageType: t, body: `result = reflect(a, b);` })
);

addOp('refract', 'vector', ['vec2f', 'vec3f', 'vec4f', 'vec2<f16>', 'vec3<f16>', 'vec4<f16>'],
  (t) => {
    const s = scalarOf(t) === 'f16' ? '0.5h' : '0.5';
    return { storageType: t, body: `result = refract(a, b, ${s});` };
  }
);

addOp('faceForward', 'vector', ['vec2f', 'vec3f', 'vec4f', 'vec2<f16>', 'vec3<f16>', 'vec4<f16>'],
  (t) => ({ storageType: t, body: `result = faceForward(a, b, a);` })
);

// --- Conversion functions ---
const convTargets = [
  { name: 'f32()', from: ['i32', 'u32', 'f16'], to: 'f32', category: 'conversion' },
  { name: 'i32()', from: ['f32', 'u32', 'f16'], to: 'i32', category: 'conversion' },
  { name: 'u32()', from: ['f32', 'i32', 'f16'], to: 'u32', category: 'conversion' },
  { name: 'f16()', from: ['f32', 'i32', 'u32'], to: 'f16', category: 'conversion' },
];
for (const conv of convTargets) {
  for (const src of conv.from) {
    addOp(conv.name, 'conversion', [src],
      (t) => ({
        storageType: conv.to,
        body: `result = ${conv.to}(a);`,
        aType: t,
        labelType: `${t} -> ${conv.to}`,
      })
    );
  }
}

// countOneBits, countLeadingZeros, countTrailingZeros, firstLeadingBit, firstTrailingBit
const bitCountFns = ['countOneBits', 'countLeadingZeros', 'countTrailingZeros',
                     'firstLeadingBit', 'firstTrailingBit'];
for (const fn of bitCountFns) {
  addOp(fn, 'bitwise', [...WGSL_TYPES.scalar_int, ...WGSL_TYPES.vec_int],
    (t) => ({ storageType: t, body: `result = ${fn}(a);` })
  );
}

// reverseBits, insertBits, extractBits
addOp('reverseBits', 'bitwise', [...WGSL_TYPES.scalar_int, ...WGSL_TYPES.vec_int],
  (t) => ({ storageType: t, body: `result = reverseBits(a);` })
);
addOp('insertBits', 'bitwise', [...WGSL_TYPES.scalar_int, ...WGSL_TYPES.vec_int],
  (t) => ({ storageType: t, body: `result = insertBits(a, b, 0u, 8u);` })
);
addOp('extractBits', 'bitwise', [...WGSL_TYPES.scalar_int, ...WGSL_TYPES.vec_int],
  (t) => ({ storageType: t, body: `result = extractBits(a, 0u, 8u);` })
);

// Determinant
addOp('determinant', 'matrix', WGSL_TYPES.mat,
  (t) => ({ storageType: 'f32', body: `result = determinant(a);`, aType: t })
);

// Transpose
addOp('transpose', 'matrix', WGSL_TYPES.mat,
  (t) => ({ storageType: t, body: `result = transpose(a);` })
);

// --- Texture sampling operations ---
// These use the fragment pipeline with a fullscreen-triangle render pass.
// The `gen()` return adds: pipeline:'fragment', textures:[], samplers:[]

const TEXTURE_FORMATS = ['rgba8unorm', 'rgba16float', 'rgba32float', 'r32float', 'rg32float'];

// textureSample — 2D, per-filter
for (const filter of ['nearest', 'linear']) {
  addOp(`textureSample (${filter})`, 'texture', TEXTURE_FORMATS, (fmt) => ({
    pipeline: 'fragment',
    storageType: 'vec4f',
    labelType: fmt,
    textures: [{ binding: 0, format: fmt, dimension: '2d', viewDimension: '2d', size: [256, 256, 1] }],
    samplers: [{ binding: 1, descriptor: { magFilter: filter, minFilter: filter } }],
    body: `result = textureSample(tex, samp, coord);`,
  }));
}

// textureSample — 3D, per-filter
for (const filter of ['nearest', 'linear']) {
  addOp(`textureSample 3D (${filter})`, 'texture', TEXTURE_FORMATS, (fmt) => ({
    pipeline: 'fragment',
    storageType: 'vec4f',
    labelType: fmt,
    textures: [{ binding: 0, format: fmt, dimension: '3d', viewDimension: '3d', size: [32, 32, 32] }],
    samplers: [{ binding: 1, descriptor: { magFilter: filter, minFilter: filter } }],
    body: `result = textureSample(tex, samp, vec3f(coord, 0.5));`,
  }));
}

// textureSample — cube, per-filter
for (const filter of ['nearest', 'linear']) {
  addOp(`textureSample cube (${filter})`, 'texture', TEXTURE_FORMATS, (fmt) => ({
    pipeline: 'fragment',
    storageType: 'vec4f',
    labelType: fmt,
    textures: [{ binding: 0, format: fmt, dimension: '2d', viewDimension: 'cube', size: [64, 64, 6] }],
    samplers: [{ binding: 1, descriptor: { magFilter: filter, minFilter: filter } }],
    body: `result = textureSample(tex, samp, normalize(vec3f(coord * 2.0 - 1.0, 1.0)));`,
  }));
}

// textureSampleLevel — 2D, explicit mip level
addOp('textureSampleLevel', 'texture', TEXTURE_FORMATS, (fmt) => ({
  pipeline: 'fragment',
  storageType: 'vec4f',
  labelType: fmt,
  textures: [{ binding: 0, format: fmt, dimension: '2d', viewDimension: '2d', size: [256, 256, 1] }],
  samplers: [{ binding: 1, descriptor: { magFilter: 'linear', minFilter: 'linear' } }],
  body: `result = textureSampleLevel(tex, samp, coord, 0.0);`,
}));

// textureSampleBias — 2D, mip bias
addOp('textureSampleBias', 'texture', TEXTURE_FORMATS, (fmt) => ({
  pipeline: 'fragment',
  storageType: 'vec4f',
  labelType: fmt,
  textures: [{ binding: 0, format: fmt, dimension: '2d', viewDimension: '2d', size: [256, 256, 1] }],
  samplers: [{ binding: 1, descriptor: { magFilter: 'linear', minFilter: 'linear' } }],
  body: `result = textureSampleBias(tex, samp, coord, 1.0);`,
}));

// textureSampleGrad — 2D, explicit gradients
addOp('textureSampleGrad', 'texture', TEXTURE_FORMATS, (fmt) => ({
  pipeline: 'fragment',
  storageType: 'vec4f',
  labelType: fmt,
  textures: [{ binding: 0, format: fmt, dimension: '2d', viewDimension: '2d', size: [256, 256, 1] }],
  samplers: [{ binding: 1, descriptor: { magFilter: 'linear', minFilter: 'linear' } }],
  body: `result = textureSampleGrad(tex, samp, coord, vec2f(0.001, 0.0), vec2f(0.0, 0.001));`,
}));

// textureSampleCompare — depth texture + comparison sampler
addOp('textureSampleCompare', 'texture', ['depth32float'], (fmt) => ({
  pipeline: 'fragment',
  storageType: 'vec4f',
  labelType: fmt,
  textures: [{ binding: 0, format: 'depth32float', dimension: '2d', viewDimension: '2d', size: [256, 256, 1], sampleType: 'depth' }],
  samplers: [{ binding: 1, type: 'comparison', descriptor: { compare: 'less' } }],
  body: `result = vec4f(textureSampleCompare(tex, samp, coord, 0.5), 0.0, 0.0, 1.0);`,
}));

// --- Fragment-only derivative operations ---
// These compute screen-space partial derivatives; no textures needed.

const derivUnary = [
  ['dpdx', 'dpdx'], ['dpdxCoarse', 'dpdxCoarse'], ['dpdxFine', 'dpdxFine'],
  ['dpdy', 'dpdy'], ['dpdyCoarse', 'dpdyCoarse'], ['dpdyFine', 'dpdyFine'],
  ['fwidth', 'fwidth'], ['fwidthCoarse', 'fwidthCoarse'], ['fwidthFine', 'fwidthFine'],
];
for (const [name, fn] of derivUnary) {
  addOp(name, 'derivative', ['f32'], () => ({
    pipeline: 'fragment',
    storageType: 'vec4f',
    labelType: 'f32',
    textures: [],
    samplers: [],
    body: `result = vec4f(${fn}(coord.x), ${fn}(coord.y), ${fn}(coord.x + coord.y), 1.0);`,
  }));
}

// textureLoad — integer coords, no sampler
addOp('textureLoad', 'texture', TEXTURE_FORMATS, (fmt) => ({
  pipeline: 'fragment',
  storageType: 'vec4f',
  labelType: fmt,
  textures: [{ binding: 0, format: fmt, dimension: '2d', viewDimension: '2d', size: [256, 256, 1] }],
  samplers: [],
  body: `let ts = textureDimensions(tex, 0);
    let ic = vec2i(i32(coord.x * f32(ts.x - 1u)), i32(coord.y * f32(ts.y - 1u)));
    result = textureLoad(tex, ic, 0);`,
}));
