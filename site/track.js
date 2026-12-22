// The car's nose points along -X. Build independent, batched parts in car space.
function createTrack(T, state, art, profile, canvas, gl) {
  const renderer = new T.WebGLRenderer({ canvas, context: gl, alpha: true, antialias: true });
  const scene = new T.Scene(),
    camera = new T.PerspectiveCamera(36, 1, 0.05, 90);
  const V = T.Vector3,
    { PI, sin, cos, sqrt, abs, max, min } = Math;
  const smooth = (a, b, x) => {
    const t = max(0, min(1, (x - a) / (b - a)));
    return t * t * (3 - 2 * t);
  };
  const mix = (a, b, t) => a + (b - a) * t;
  let seed = 481;
  const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const root = new T.Group();
  scene.add(root);

  // Analytic studio reflections. Finish 0 is satin, 1 lacquer, 2 glass, 3 light, 4 alloy.
  const finish = new T.ShaderMaterial({
    side: T.DoubleSide,
    vertexShader: `
      attribute vec4 coat;
      varying vec4 paint;
      varying vec3 n, p;
      void main(){
        paint=coat;
        n=mat3(modelMatrix)*normal;
        p=(modelMatrix*vec4(position,1.)).xyz;
        gl_Position=projectionMatrix*viewMatrix*vec4(p,1.);
      }`,
    fragmentShader: `
      varying vec4 paint;
      varying vec3 n,p;
      float band(float x,float a,float w){return 1.-smoothstep(0.,w,abs(x-a));}
      void main(){
        vec3 N=normalize(n), V=normalize(cameraPosition-p);
        if(dot(N,V)<0.) N=-N;
        vec3 R=reflect(-V,N);
        float F=pow(1.-max(dot(N,V),0.),3.);
        float k=paint.w;
        float gloss=k<.5?.18:(k<1.5?1.:(k<2.5?1.25:1.5));
        float up=N.y*.5+.5;
        float key=max(dot(N,normalize(vec3(-.58,.75,-.3))),0.);
        float h=R.y+.09*R.x;
        vec3 C=paint.rgb*(.19+.52*up*up+.57*key+.17*max(0.,-N.x));
        vec3 env=vec3(.35,.54,.76)*(.13+.46*max(R.y,0.)+.66*band(h,.28,.25));
        env+=vec3(.67,.85,1.)*(.65*band(h,.35,.045)+.35*band(h,.43,.018)+.5*band(R.z+.28*R.x,-.65,.13)*max(0.,R.y));
        env+=vec3(1.,.32,.09)*(.85*band(h,-.07,.1)*smoothstep(-.3,.65,R.x)+.25*band(h,-.52,.08));
        float strip=band(R.x+.32*R.z,-.54,.1)*smoothstep(.3,.5,h);
        env+=vec3(.94,.98,1.)*strip;
        if(k>.5 && k<1.5) {
          C*=vec3(1.28,.86,.62);
          C+=vec3(.25,.052,.004)*max(N.z,0.);
        }
        // Break the overhead light into individual lamps reflected in the glazing.
        bool glass=k>1.5 && k<2.5;
        if (glass) {
          float lamps=band(fract((R.x+.22*R.z)*17.),.5,.47);
          float canopy=band(h-.12*R.z,.61,.047)+.6*band(h-.12*R.z,.69,.024);
          env+=vec3(.76,.88,1.)*lamps*canopy*.97;
          C+=vec3(.008,.026,.045)*smoothstep(-.15,.75,R.y);
        }
        float spec=glass?.21:.108;
        C+=env*gloss*(spec+.92*F);
        C+=vec3(.22,.33,.46)*pow(max(0.,dot(R,normalize(vec3(.35,.68,-.61)))),34.)*gloss*(k>1.5 && k<2.5?.25:1.);
        C+=vec3(.75,.86,1.)*F*(.08+up*.39);
        C+=vec3(1.,.35,.06)*F*smoothstep(-.5,.5,N.x)*.73;
        C+=vec3(.42,.67,1.)*pow(F,.75)*smoothstep(.0,.7,N.y)*.23;
        C+=vec3(1.,.23,.04)*max(0.,N.x)*max(0.,-N.y+.18)*.5;
        if (k>3.5) {
          C=mix(C,paint.rgb*vec3(.82,.92,1.)*(.7+.5*up),.54);
          C+=env*.29;
        }
        C*=smoothstep(-.23,.45,p.y)*.68+.32;
        if(k>2.5 && k<3.5) C=paint.rgb;
        gl_FragColor=vec4(C,1.);
      }`,
  });
  function coat(hex, k = 0) {
    return [(hex >> 16) / 255, ((hex >> 8) & 255) / 255, (hex & 255) / 255, k];
  }
  const orange = coat(0xff5308, 1),
    red = coat(0xaa2403, 1),
    black = coat(0x101218),
    rubber = coat(0x242831),
    carbon = coat(0x222630, 1),
    alloy = coat(0x68717b, 4),
    smoked = coat(0x060911, 2),
    white = coat(0xf8ffff, 3),
    amber = coat(0xff5721, 3);
  let pos = [],
    normals = [],
    colors = [];
  function vertex(a, n, c) {
    pos.push(...a);
    normals.push(...n);
    colors.push(...c);
  }
  function face(c, a, b, d, e) {
    const n = new V()
      .subVectors(new V(...b), new V(...a))
      .cross(new V().subVectors(new V(...(e || d)), new V(...a)))
      .normalize()
      .toArray();
    vertex(a, n, c);
    vertex(b, n, c);
    vertex(d, n, c);
    if (e) {
      vertex(a, n, c);
      vertex(d, n, c);
      vertex(e, n, c);
    }
  }
  // Share normals along a curve, but leave panel steps and hard edges crisp.
  function soften() {
    const joints = new Map();
    for (let i = 0; i < pos.length; i += 3) {
      const key = pos
        .slice(i, i + 3)
        .map((x) => Math.round(x * 1e4))
        .join('/');
      if (!joints.has(key)) joints.set(key, []);
      joints.get(key).push(i);
    }
    const raw = normals.slice(),
      n = new V(),
      v = new V(),
      sum = new V();
    for (const joint of joints.values())
      for (const i of joint) {
        sum.set(0, 0, 0);
        n.fromArray(raw, i);
        for (const j of joint) {
          const d = n.dot(v.fromArray(raw, j));
          if (abs(d) > 0.84) sum.addScaledVector(v, Math.sign(d));
        }
        sum.normalize().toArray(normals, i);
      }
  }
  function flush(parent = root) {
    const geo = new T.BufferGeometry();
    for (const [key, values, n] of [
      ['position', pos, 3],
      ['normal', normals, 3],
      ['coat', colors, 4],
    ])
      geo.setAttribute(key, new T.Float32BufferAttribute(values, n));
    const obj = new T.Mesh(geo, finish);
    parent.add(obj);
    pos = [];
    normals = [];
    colors = [];
    return obj;
  }
  function strip(a, b, paints) {
    for (let i = 0; i < a.length - 1; i++) face(paints[i] || paints[0], a[i], a[i + 1], b[i + 1], b[i]);
  }
  function box(c, x, y, z, l, h, w) {
    const ring = (t) =>
      [
        [-1, -1],
        [1, -1],
        [1, 1],
        [-1, 1],
        [-1, -1],
      ].map(([i, j]) => [x + (i * l) / 2, y + (j * h) / 2, z + (t * w) / 2]);
    strip(ring(-1), ring(1), [c]);
    for (const t of [-1, 1]) face(c, ...ring(t));
  }
  // Loft a symmetric half-section through each longitudinal station.
  function loft(rows, paints) {
    for (const s of [-1, 1]) {
      let prev;
      for (const [x, ...pairs] of rows) {
        const row = pairs.map(([y, z]) => [x, y, s * z]);
        if (prev) strip(prev, row, paints);
        prev = row;
      }
    }
  }
  const axles = [-1.46, 1.48],
    radius = 0.465;
  box(black, 0, 0.34, 0, 3.95, 0.42, 1.48);
  box(carbon, 0, 0.155, 0, 4.18, 0.11, 1.56);
  for (const s of [-1, 1]) {
    box(black, 0, 0.345, 0.834 * s, 1.95, 0.39, 0.225);
    box(carbon, 0.05, 0.144, 1.025 * s, 2.14, 0.088, 0.19);
    box(amber, 0.1, 0.145, 1.122 * s, 1.85, 0.018, 0.012);
  }
  // With the body lifted, the suspension, axle hubs and sill ribs are exposed.
  for (const s of [-1, 1]) {
    for (let i = 0; i < 12; i++) {
      box(carbon, -0.803 + i * 0.143, 0.344, s * 0.948, 0.056, 0.23, 0.028);
    }
    box(alloy, 0, 0.486, s * 0.95, 1.904, 0.019, 0.02);
    for (const x of axles) {
      box(carbon, x, 0.457, s * 0.744, 0.57, 0.188, 0.248);
      box(alloy, x, 0.478, s * 0.888, 0.248, 0.143, 0.068);
      box(orange, x, 0.461, s * 0.944, 0.156, 0.157, 0.046);
    }
  }
  flush();
  // x, hood height, shoulder height, outer half-width, lower edge
  const sections = [
    [-2.47, 0.43, 0.43, 0.74, 0.2],
    [-2.39, 0.545, 0.61, 0.954, 0.22],
    [-2.22, 0.61, 0.73, 1.035, 0.24],
    [-1.99, 0.67, 0.88, 1.077, 0.25],
    [-1.77, 0.717, 0.977, 1.09, 0.28],
    [-1.48, 0.76, 1.03, 1.1, 0.32],
    [-1.19, 0.78, 0.99, 1.082, 0.31],
    [-0.94, 0.803, 0.91, 1.059, 0.295],
    [-0.65, 0.82, 0.837, 1.036, 0.28],
    [-0.19, 0.84, 0.823, 1.013, 0.26],
    [0.48, 0.86, 0.86, 1.045, 0.26],
    [0.91, 0.932, 0.944, 1.09, 0.265],
    [1.2, 0.948, 1.017, 1.11, 0.28],
    [1.52, 0.94, 1.047, 1.12, 0.32],
    [1.82, 0.916, 1.008, 1.112, 0.31],
    [2.07, 0.9, 0.951, 1.09, 0.32],
    [2.33, 0.88, 0.9, 1.01, 0.36],
  ];
  const stations = [];
  for (let i = 1; i < sections.length; i++) {
    const a = sections[i - 1],
      b = sections[i];
    const before = sections[max(0, i - 2)],
      after = sections[min(sections.length - 1, i + 1)];
    // Cubic sections keep the moving softbox reflections continuous on the fenders.
    for (let j = 0; j < 10; j++) {
      const t = j / 10;
      stations.push(
        a.map((v, k) => {
          const m = (b[k] - before[k]) / (b[0] - before[0]);
          const n = (after[k] - v) / (after[0] - a[0]);
          return mix(v, b[k], t * t * (3 - 2 * t)) + (b[0] - a[0]) * t * (1 - t) * (m * (1 - t) - n * t);
        })
      );
    }
  }
  stations.push(sections.at(-1));
  loft(
    stations.map(([x, h, f, w, b]) => {
      const dx = min(...axles.map((a) => abs(a - x)));
      const edge = dx < 0.51 ? radius + sqrt(0.51 ** 2 - dx ** 2) : b;
      const y = max(edge + 0.024, f - 0.084);
      const door = x > -0.94 && x < 0.96;
      return [
        x,
        [h, 0],
        [h, 0.255],
        [h + 0.022, 0.276],
        [h + 0.018, w * 0.56],
        [f - 0.028, w * 0.75],
        [f, w * 0.87],
        [f - 0.018, w * 0.97],
        [y, w],
        [mix(y, edge, 0.32), w - 0.009],
        [edge, door ? w - 0.075 : w],
        [edge - 0.012, w - 0.045],
        [edge - 0.01, w - 0.3],
      ];
    }),
    [orange, red, orange, orange, orange, orange, orange, orange, orange, red, black]
  );
  for (const s of [-1, 1]) {
    const pt = (x, y, z) => [x, y, z * s];
    // Blades inside the side intakes and rocker panels
    face(black, pt(-0.46, 0.32, 1.005), pt(0.86, 0.78, 1.086), pt(1, 0.72, 1.09), pt(0.89, 0.28, 1.07));
    face(carbon, pt(-0.52, 0.27, 1.031), pt(0.94, 0.544, 1.1), pt(0.89, 0.29, 1.103), pt(-0.58, 0.215, 1.052));
    face(orange, pt(-0.97, 0.26, 1.04), pt(0.91, 0.419, 1.111), pt(0.89, 0.26, 1.11), pt(-0.91, 0.188, 1.07));
    for (let j = 0; j < 3; j++) {
      const x = -0.87 + 0.102 * j;
      face(
        black,
        pt(x, 0.65, 1.064),
        pt(x + 0.056, 0.653, 1.06),
        pt(x + 0.18, 0.352, 1.046),
        pt(x + 0.126, 0.347, 1.048)
      );
    }
    // Satin side graphic
    for (let j = 0; j < 3; j++) {
      const x = -0.32 + 0.127 * j;
      face(
        coat(0xffe4c2, 3),
        pt(x, 0.522, 1.024),
        pt(x + 0.084, 0.522, 1.024),
        pt(x + 0.25, 0.741, 1.035),
        pt(x + 0.162, 0.741, 1.035)
      );
    }
    // Hood inlets
    face(
      black,
      pt(-2.09, 0.699, 0.32),
      pt(-1.24, 0.832, 0.383),
      pt(-1.16, 0.866, 0.67),
      pt(-1.96, 0.749, 0.59)
    );
    for (let j = 0; j < 3; j++) {
      const x = -1.64 + j * 0.125;
      face(
        carbon,
        pt(x, 0.779 + j * 0.018, 0.41),
        pt(x + 0.036, 0.787 + j * 0.018, 0.41),
        pt(x + 0.13, 0.849 + j * 0.008, 0.63),
        pt(x + 0.102, 0.849 + j * 0.008, 0.63)
      );
    }
    // Swept stalk anchored to the shoulder below the removable glass.
    face(carbon, pt(-0.56, 0.8, 0.87), pt(-0.46, 0.8, 0.86), pt(-0.43, 0.97, 1.08), pt(-0.5, 0.96, 1.07));
    face(black, pt(-0.46, 0.8, 0.86), pt(-0.44, 0.81, 0.9), pt(-0.41, 0.965, 1.1), pt(-0.43, 0.97, 1.08));
    face(
      smoked,
      pt(-0.403, 0.96, 1.005),
      pt(-0.403, 1.032, 1.029),
      pt(-0.403, 1.026, 1.179),
      pt(-0.403, 0.968, 1.2)
    );
  }
  loft(
    [
      [-0.61, [0.992, 1.076], [1.006, 1.088], [1.004, 1.1], [0.99, 1.105], [0.989, 1.087], [0.992, 1.076]],
      [-0.54, [0.964, 1.013], [1.043, 1.044], [1.036, 1.155], [0.983, 1.187], [0.944, 1.144], [0.964, 1.013]],
      [-0.405, [0.96, 0.998], [1.04, 1.024], [1.036, 1.18], [0.976, 1.21], [0.943, 1.198], [0.96, 0.998]],
    ],
    [red, orange, orange, carbon, black]
  );
  loft(
    [
      [-2.469, [0.434, 0], [0.435, 0.717], [0.382, 0.75], [0.256, 0.75], [0.155, 0.69], [0.13, 0]],
      [-2.386, [0.54, 0], [0.554, 0.765], [0.472, 0.925], [0.24, 0.958], [0.152, 0.94], [0.13, 0]],
      [-2.18, [0.55, 0], [0.64, 0.83], [0.54, 1.038], [0.234, 1.048], [0.155, 1.049], [0.13, 0]],
    ],
    [orange, orange, black, red, carbon]
  );
  box(black, -2.43, 0.298, 0, 0.099, 0.273, 1.46);
  box(black, -2.452, 0.268, 0, 0.069, 0.143, 1.17);
  for (let j = -10; j <= 10; j++) box(black, -2.48, 0.29, j * 0.066, 0.025, 0.22, 0.019);
  box(carbon, -2.478, 0.196, 0, 0.036, 0.039, 1.504);
  box(orange, -2.47, 0.434, 0, 0.048, 0.066, 1.49);
  loft(
    [
      [-2.56, [0.147, 0], [0.149, 0.68], [0.112, 0.68], [0.106, 0]],
      [-2.5, [0.17, 0], [0.186, 0.925], [0.114, 0.946], [0.106, 0]],
      [-2.2, [0.162, 0], [0.192, 1.105], [0.121, 1.11], [0.106, 0]],
      [-1.976, [0.16, 0], [0.172, 1.09], [0.125, 1.09], [0.106, 0]],
    ],
    [carbon, black]
  );
  for (const s of [-1, 1]) {
    const pt = (x, y, z) => [x, y, s * z];
    face(
      black,
      pt(-2.484, 0.446, 0.591),
      pt(-2.44, 0.447, 0.964),
      pt(-2.467, 0.172, 0.93),
      pt(-2.509, 0.17, 0.626)
    );
    face(
      orange,
      pt(-2.517, 0.17, 0.625),
      pt(-2.498, 0.447, 0.457),
      pt(-2.493, 0.456, 0.56),
      pt(-2.509, 0.17, 0.721)
    );
    face(
      orange,
      pt(-2.481, 0.445, 0.541),
      pt(-2.449, 0.47, 0.971),
      pt(-2.458, 0.409, 0.941),
      pt(-2.498, 0.382, 0.542)
    );
    face(
      carbon,
      pt(-2.51, 0.178, 0.659),
      pt(-2.483, 0.212, 0.919),
      pt(-2.465, 0.13, 0.945),
      pt(-2.519, 0.13, 0.624)
    );
    face(
      orange,
      pt(-2.499, 0.178, 0.91),
      pt(-2.454, 0.45, 0.928),
      pt(-2.308, 0.477, 1.049),
      pt(-2.329, 0.185, 1.065)
    );
    face(
      orange,
      pt(-2.321, 0.748, 0.985),
      pt(-2.195, 0.772, 0.958),
      pt(-2.212, 0.438, 1.047),
      pt(-2.421, 0.465, 0.948)
    );
    face(
      orange,
      pt(-2.321, 0.748, 0.985),
      pt(-2.195, 0.772, 0.958),
      pt(-2.306, 0.669, 0.726),
      pt(-2.417, 0.586, 0.616)
    );
    face(
      black,
      pt(-2.49, 0.467, 0.407),
      pt(-2.417, 0.586, 0.616),
      pt(-2.341, 0.748, 1.036),
      pt(-2.448, 0.465, 0.959)
    );
    for (let j = 0; j < 2; j++) {
      const y = 0.503 + j * 0.063;
      face(
        white,
        pt(-2.501 + j * 0.027, y, 0.493 + j * 0.034),
        pt(-2.489 + j * 0.026, y + 0.028, 0.51 + j * 0.03),
        pt(-2.405 + j * 0.031, y + 0.13, 1.008),
        pt(-2.426 + j * 0.031, y + 0.098, 1.004)
      );
    }
  }
  box(black, 2.25, 0.59, 0, 0.171, 0.55, 1.98);
  box(amber, 2.345, 0.77, 0, 0.022, 0.043, 1.86);
  // Cooling vanes across the rear deck peek out during assembly.
  for (let i = 0; i < 4; i++) {
    box(carbon, 1.7 + i * 0.114, 0.946 - i * 0.01, 0, 0.065, 0.024, 1.08);
  }
  // The canopy lifts to reveal the computer and its two banks of cooling fins.
  loft(
    [
      [-0.79, [0.864, 0], [0.864, 0.42], [0.831, 0.5], [0.811, 0.5]],
      [-0.52, [0.92, 0], [0.92, 0.56], [0.866, 0.635], [0.812, 0.635]],
      [0.62, [0.965, 0], [0.965, 0.57], [0.909, 0.666], [0.836, 0.666]],
      [1.07, [0.996, 0], [0.996, 0.44], [0.966, 0.57], [0.904, 0.57]],
    ],
    [black, carbon, black]
  );
  box(carbon, 0.061, 0.956, 0, 0.76, 0.096, 0.63);
  box(amber, 0.061, 1.008, 0, 0.616, 0.015, 0.53);
  box(black, 0.061, 1.023, 0, 0.58, 0.018, 0.495);
  for (let i = 0; i < 3; i++) {
    const x = -0.121 + 0.126 * i;
    face(
      amber,
      [x, 1.034, 0.137],
      [x + 0.078, 1.034, 0.137],
      [x + 0.171, 1.034, -0.137],
      [x + 0.093, 1.034, -0.137]
    );
  }
  for (const s of [-1, 1]) {
    for (let i = 0; i < 12; i++) {
      box(carbon, -0.443 + i * 0.093, 0.932 + 0.004 * i, s * 0.438, 0.047, 0.068, 0.19);
    }
    box(alloy, 0.122, 0.981, s * 0.344, 0.842, 0.029, 0.022);
    for (let i = 0; i < 3; i++) {
      box(carbon, 0.669 + i * 0.127, 0.969 + i * 0.009, s * 0.21, 0.062, 0.057, 0.372);
    }
  }
  soften();
  const shell = flush();
  loft(
    [
      [-1.08, [0.792, 0], [0.798, 0.46], [0.813, 0.62], [0.797, 0.77], [0.747, 0.78]],
      [-0.72, [1.018, 0], [1.003, 0.466], [0.98, 0.611], [0.838, 0.779], [0.794, 0.833]],
      [-0.18, [1.293, 0], [1.266, 0.47], [1.218, 0.604], [0.87, 0.804], [0.802, 0.857]],
      [0.12, [1.343, 0], [1.319, 0.48], [1.267, 0.613], [0.88, 0.806], [0.819, 0.86]],
      [0.64, [1.32, 0], [1.299, 0.48], [1.24, 0.62], [0.91, 0.814], [0.828, 0.869]],
      [0.94, [1.24, 0], [1.196, 0.503], [1.167, 0.66], [0.952, 0.813], [0.883, 0.851]],
      [1.61, [0.914, 0], [0.934, 0.52], [0.959, 0.68], [0.984, 0.793], [0.91, 0.831]],
    ],
    [smoked, smoked, smoked, black]
  );
  loft(
    [
      [-0.19, [1.296, 0], [1.28, 0.492], [1.23, 0.623], [1.208, 0.61]],
      [0.1, [1.354, 0], [1.338, 0.49], [1.28, 0.633], [1.25, 0.61]],
      [0.64, [1.343, 0], [1.318, 0.502], [1.252, 0.649], [1.224, 0.62]],
      [0.869, [1.276, 0], [1.242, 0.52], [1.2, 0.664], [1.178, 0.64]],
    ],
    [carbon, orange, black]
  );
  for (const s of [-1, 1]) {
    const p = (x, y, z) => [x, y, s * z];
    face(
      orange,
      p(-0.18, 1.23, 0.623),
      p(-0.115, 1.235, 0.64),
      p(-0.733, 0.823, 0.841),
      p(-0.876, 0.821, 0.808)
    );
    face(orange, p(0.59, 1.26, 0.642), p(0.78, 1.226, 0.657), p(1.66, 0.972, 0.858), p(0.887, 0.914, 0.85));
    face(red, p(0.574, 1.245, 0.64), p(0.616, 1.256, 0.655), p(0.899, 0.904, 0.87), p(0.771, 0.889, 0.855));
  }
  soften();
  const cabin = flush();
  for (const s of [-1, 1]) {
    const pt = (x, y, z) => [x, y, s * z];
    face(carbon, pt(1.79, 0.89, 0.57), pt(1.99, 0.89, 0.57), pt(2.14, 1.27, 0.57), pt(2.03, 1.27, 0.57));
    face(black, pt(1.79, 0.89, 0.57), pt(1.79, 0.89, 0.61), pt(2.03, 1.27, 0.61), pt(2.03, 1.27, 0.57));
    const endplate = (z) => [pt(1.86, 1.253, z), pt(1.92, 1.342, z), pt(2.38, 1.438, z), pt(2.309, 1.207, z)];
    face(carbon, ...endplate(1.12));
    face(black, ...endplate(1.15));
    strip(endplate(1.12), endplate(1.15), [red, orange, red]);
    face(
      orange,
      pt(1.92, 1.343, 1.151),
      pt(2.38, 1.439, 1.151),
      pt(2.364, 1.399, 1.151),
      pt(1.9, 1.316, 1.151)
    );
  }
  loft(
    [
      [1.891, [1.25, 0], [1.25, 1.128], [1.228, 1.128], [1.228, 0]],
      [2.02, [1.293, 0], [1.293, 1.128], [1.237, 1.128], [1.237, 0]],
      [2.309, [1.348, 0], [1.348, 1.128], [1.322, 1.128], [1.322, 0]],
    ],
    [carbon, black, black]
  );
  box(orange, 2.299, 1.347, 0, 0.035, 0.019, 2.25);
  const wing = flush();

  const wheels = [];
  function lathe(profile, paints, s, steps = 54) {
    let prev;
    for (let i = 0; i <= steps; i++) {
      const a = (i * PI * 2) / steps;
      const row = profile.map(([r, z]) => [cos(a) * r, sin(a) * r, s * z]);
      if (prev) strip(prev, row, paints);
      prev = row;
    }
  }
  for (const x of axles)
    for (const s of [-1, 1]) {
      lathe(
        [
          [0.01, -0.17],
          [0.39, -0.17],
          [0.454, -0.148],
          [radius, -0.117],
          ...[-0.074, 0, 0.074].flatMap((z) => [
            [radius, z - 0.01],
            [0.45, z],
            [radius, z + 0.01],
          ]),
          [radius, 0.117],
          [0.454, 0.15],
          [0.408, 0.178],
          [0.385, 0.181],
          [0.352, 0.178],
          [0.342, 0.156],
          [0.338, 0.17],
          [0.329, 0.172],
          [0.317, 0.16],
          [0.32, 0.105],
          [0.3, 0.09],
          [0, 0.09],
        ],
        [
          black,
          rubber,
          black,
          ...Array(3).fill([rubber, black, black]).flat(),
          rubber,
          rubber,
          black,
          rubber,
          black,
          rubber,
          alloy,
          carbon,
          alloy,
          carbon,
          black,
          black,
        ],
        s
      );
      lathe(
        [
          [0, 0.118],
          [0.259, 0.118],
          [0.265, 0.11],
          [0.265, 0.1],
        ],
        [coat(0x494a4b), carbon, black],
        s
      );
      box(orange, 0.211, 0.024, 0.136 * s, 0.088, 0.248, 0.032);
      for (let j = 0; j < 10; j++) {
        const angle = (j * PI) / 5;
        const polar = (a, r, d) => [cos(angle + a) * r, sin(angle + a) * r, s * d];
        face(
          carbon,
          polar(-0.34, 0.064, 0.18),
          polar(0.42, 0.063, 0.18),
          polar(0.36, 0.328, 0.154),
          polar(0.17, 0.328, 0.154)
        );
        face(
          alloy,
          polar(-0.34, 0.064, 0.18),
          polar(-0.34, 0.064, 0.16),
          polar(0.14, 0.328, 0.151),
          polar(0.17, 0.328, 0.154)
        );
        face(
          alloy,
          polar(0.06, 0.162, 0.165),
          polar(0.12, 0.162, 0.165),
          polar(-0.11, 0.328, 0.151),
          polar(-0.16, 0.328, 0.151)
        );
        // Machined edge, recessed centre fasteners and a drilled brake disc.
        face(
          alloy,
          polar(-0.12, 0.1, 0.18),
          polar(-0.044, 0.1, 0.18),
          polar(0.219, 0.328, 0.156),
          polar(0.17, 0.328, 0.156)
        );
        if (j % 2 === 0) box(alloy, cos(angle) * 0.065, sin(angle) * 0.065, s * 0.192, 0.018, 0.018, 0.015);
        for (const t of [0, 0.26])
          face(
            black,
            polar(t, 0.209, 0.12),
            polar(t + 0.08, 0.212, 0.12),
            polar(t + 0.07, 0.23, 0.12),
            polar(t, 0.228, 0.12)
          );
        if (j % 5 === 0)
          face(
            amber,
            polar(-0.19, 0.37, 0.186),
            polar(0.28, 0.37, 0.186),
            polar(0.28, 0.378, 0.186),
            polar(-0.19, 0.378, 0.186)
          );
      }
      lathe(
        [
          [0, 0.2],
          [0.04, 0.2],
          [0.048, 0.188],
          [0.078, 0.188],
          [0.089, 0.177],
          [0.089, 0.125],
        ],
        [black, orange, carbon, alloy, black],
        s,
        24
      );
      const wheel = flush();
      wheel.position.set(x, radius, 0.963 * s);
      wheels.push(wheel);
    }

  // Truncate an icosahedron at one third of each edge to create stitched ball panels.
  const ico = [],
    gold = (sqrt(5) + 1) / 2;
  for (const s of [-1, 1])
    for (const t of [-gold, gold]) ico.push(new V(0, s, t), new V(t, 0, s), new V(s, t, 0));
  const ball = new T.Group();
  scene.add(ball);
  function panel(corners, dark) {
    const mid = corners.reduce((v, p) => v.add(p), new V()).normalize();
    const e = corners[0].clone().normalize(),
      f = mid.clone().cross(e).normalize(),
      g = f.clone().cross(mid);
    const angle = (p) => Math.atan2(f.dot(p), g.dot(p));
    corners.sort((a, b) => angle(a) - angle(b));
    const layers = dark
      ? [
          [1, 0.945],
          [0.94, 0.973],
          [0.84, 0.982],
          [0.68, 1],
          [0.51, 0.996],
          [0.4, 1],
          [0.32, 1],
          [0.25, 0.996],
          [0, 0.99],
        ]
      : [
          [1, 0.945],
          [0.957, 0.985],
          [0.872, 0.997],
          [0.82, 1],
          [0.5, 1.012],
          [0, 1.017],
        ];
    const ceramic = coat(0xe1e8eb, 0);
    const paints = dark
      ? [black, alloy, carbon, black, carbon, amber, carbon, black]
      : [black, alloy, ceramic, ceramic, ceramic];
    let prev;
    for (let i = 0; i <= corners.length; i++) {
      const v = corners[i % corners.length].clone().normalize();
      const row = layers.map(([t, r]) => mid.clone().lerp(v, t).setLength(r).toArray());
      if (prev) strip(prev, row, paints);
      prev = row;
    }
  }
  const third = (a, b) => a.clone().lerp(b, 1 / 3);
  for (const [i, a] of ico.entries()) {
    const near = ico.filter((v) => v.distanceTo(a) === 2);
    panel(
      near.map((b) => third(a, b)),
      true
    );
    for (const b of near)
      for (const c of near)
        if (i < ico.indexOf(b) && ico.indexOf(b) < ico.indexOf(c) && b.distanceTo(c) === 2)
          panel([third(a, b), third(b, a), third(b, c), third(c, b), third(c, a), third(a, c)], false);
  }
  soften();
  flush(ball);
  ball.scale.setScalar(0.66);

  // A ribbon of fine embers behind the ball and two wheel wakes on the pitch.
  function plume(length, bend, count) {
    const points = [],
      strengths = [];
    for (let i = 0; i < count; i++) {
      const thread = i < 7;
      const from = thread ? 0 : rand() * 0.92,
        to = thread ? 0.6 + rand() * 0.4 : from + 0.001 + rand() ** 4 * 0.034;
      const offset = rand() - 0.5,
        depth = rand() - 0.5;
      const width = (thread ? 0.0025 : rand() ** 2 * 0.009) + 0.0018;
      const steps = thread ? 36 : 1;
      const point = (t, s) => [
        length * t,
        bend * t * (1 - t) + offset * (0.5 + t * 1.22) + s * width,
        depth * 0.75,
      ];
      for (let j = 0; j < steps; j++) {
        const u = mix(from, to, j / steps),
          v = mix(from, to, (j + 1) / steps);
        points.push(
          ...point(u, -1),
          ...point(v, -1),
          ...point(v, 1),
          ...point(v, 1),
          ...point(u, 1),
          ...point(u, -1)
        );
        for (const t of [u, v, v, v, u, u]) strengths.push((1 - t) * (thread ? 0.78 : 1.23));
      }
    }
    const geo = new T.BufferGeometry();
    geo.setAttribute('position', new T.Float32BufferAttribute(points, 3));
    geo.setAttribute('strength', new T.Float32BufferAttribute(strengths, 1));
    const mat = new T.ShaderMaterial({
      uniforms: { fade: { value: 1 } },
      transparent: true,
      depthWrite: false,
      side: T.DoubleSide,
      vertexShader: `attribute float strength;varying float power;
        void main(){ power=strength;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }`,
      fragmentShader: `varying float power;uniform float fade;
        void main(){gl_FragColor=vec4(1.,.14+.39*power,.056,power*fade);}`,
    });
    const mesh = new T.Mesh(geo, mat);
    scene.add(mesh);
    return mesh;
  }
  const tail = plume(6, 2.54, 225);
  const wakes = [plume(9, 0, 180), plume(9, 0, 180)];

  // Wet asphalt, contact shadows and markings all in a single floor pass.
  const data = new Uint8Array(256 * 256 * 4);
  for (let i = 0; i < data.length; i++) data[i] = rand() * 256;
  const noise = new T.DataTexture(data, 256, 256);
  noise.wrapS = noise.wrapT = T.RepeatWrapping;
  noise.magFilter = T.LinearFilter;
  noise.minFilter = T.LinearMipmapLinearFilter;
  noise.generateMipmaps = true;
  noise.needsUpdate = true;
  const uniforms = {
    grain: { value: noise },
    grid: { value: 0 },
    pitch: { value: 0 },
    wheelOut: { value: 0 },
    yaw: { value: 0 },
    bx: { value: new V() },
    car: { value: root.position },
    studio: { value: 0 },
  };
  const ground = new T.Mesh(
    new T.PlaneGeometry(105, 105),
    new T.ShaderMaterial({
      uniforms,
      transparent: true,
      vertexShader: `
      varying vec3 p;
      void main(){p=(modelMatrix*vec4(position,1.)).xyz;gl_Position=projectionMatrix*viewMatrix*vec4(p,1.);}`,
      fragmentShader: `
      uniform sampler2D grain;
      uniform float grid,pitch,studio,wheelOut,yaw;
      uniform vec3 bx,car;
      varying vec3 p;
      float area(vec2 q){return exp(-dot(q,q));}
      float line(float d,float w){float a=fwidth(d)*.65;return 1.-smoothstep(w-a,w+a+.001,abs(d));}
      void main(){
        vec2 uv=p.xz;
        vec2 q=mat2(cos(yaw),sin(yaw),-sin(yaw),cos(yaw))*(uv-car.xz);
        vec4 grit=texture2D(grain,uv*vec2(.42,1.13));
        vec4 wet=texture2D(grain,uv*vec2(.044,.28));
        float textureAmt=.32+grit.r*grit.r+wet.b*.58;
        float radial=length(q);
        float x=q.x+q.y*.65+wet.r*.35;
        float light=area(vec2((x+2.)*.45,(q.y+1.)*.24))+.46*area(vec2(x*.19,(q.y+3.)*.3));
        vec3 ice=vec3(.38,.56,.71),fire=vec3(1.,.24,.034);
        vec3 col=vec3(.06,.073,.095)+ice*(light*.46+.1)*textureAmt;
        col+=ice*area(vec2((x+2.5)*1.6,(q.y-.75)*.49))*textureAmt*.86;
        col+=fire*(1.3*area(vec2((x-2.)*.69,(q.y-1.)*.48))+.55*area(vec2((x-3.9)*1.5,q.y*.25)))*textureAmt;
        col+=fire*area(vec2(q.x*.6,(q.y-1.)*1.9))*.85;
        if(studio>.5){
          float shadow = area(q*vec2(.38,1.));
          vec3 groundColor = mix(col*.72,vec3(.01,.01,.016),shadow);
          float falloff = area(q*vec2(.33,.48));
          gl_FragColor=vec4(groundColor,falloff);
          return;
        }
        float track=uv.y-.22*uv.x;
        col+=textureAmt*(fire*(line(track-3.56,.104)+line(track-3.27,.022))+ice*line(track+2.42,.067))*(1.-pitch-grid);
        vec2 d=abs(fract(uv)-.5);
        vec2 a=fwidth(uv);
        float lattice=max(1.-smoothstep(.002,.002+a.x,d.x),1.-smoothstep(.002,.002+a.y,d.y));
        if(grid>0.){
          float angle=atan(q.y,q.x+.00001);
          float ticks=line(sin(angle*60.),.09)*line(radial-3.14,.046);
          float notches=line(sin(angle*12.),.032)*line(radial-3.18,.093);
          float ring=line(radial-3.,.014)+.18*area(vec2((radial-3.)*7.,0.));
          vec3 marks=ice*(.1+.38*lattice+.65*ticks)+fire*(ring+.84*notches);
          col=mix(col,col*.25+marks,grid);
        }
        float field=max(line(length(uv)-3.35,.048),max(line(uv.x,.045),line(abs(uv.y)-5.,.07)));
        field=max(field,line(abs(uv.x)-8.,.07));
        col=mix(col,vec3(.039,.095,.15)+ice*(.06+.09*grit.r+light*.32+.07*lattice)+vec3(.65,.85,1.)*field*.82+fire*line(abs(uv.y)-5.23,.08),pitch);
        col*=1.-.85*area(q*vec2(.47,.84));
        col*=1.-.89*area((abs(q)-vec2(1.47,.963+.96*wheelOut))*vec2(1.95,3.8));
        vec2 ballOffset=uv-bx.xz;
        col*=1.-.55*area(ballOffset*1.22);
        // A few interruption marks in the ball's projected circle keep the ball legible
        // at the point where it crosses the halfway line.
        float circle=length(ballOffset);
        float ticks=smoothstep(.12,.18,min(abs(ballOffset.x),abs(ballOffset.y)));
        col+=pitch*fire*(.72*line(circle-.96,.02)*ticks+.2*area(vec2((circle-.96)*9.,0.)));
        col+=pitch*ice*.43*line(circle-.85,.012);
        float fade=1.-smoothstep(3.7,10.,radial);
        gl_FragColor=vec4(col,mix(fade,1.,pitch));
      }`,
    })
  );
  ground.rotation.x = -PI / 2;
  scene.add(ground);

  // A far-field matte. Redraw the stands and lamp banks only when the viewport changes.
  const sky = document.createElement('canvas'),
    ctx = sky.getContext('2d');
  function stadium(w, h, mobile) {
    seed = 23;
    sky.width = w;
    sky.height = h;
    ctx.fillStyle = '#06090e';
    ctx.fillRect(0, 0, w, h);
    const width = mobile ? w * 1.55 : w;
    ctx.setTransform(width, 0, 0, width, mobile ? -w * 0.55 : 0, (mobile ? 0.73 : 0.615) * h);
    function glow(x, y, rx, ry, color) {
      ctx.save();
      ctx.translate(x, y);
      ctx.scale(rx, ry);
      const grad = ctx.createRadialGradient(0, 0, 0, 0, 0, 1);
      grad.addColorStop(0, color);
      grad.addColorStop(1, 'transparent');
      ctx.fillStyle = grad;
      ctx.fillRect(-1, -1, 2, 2);
      ctx.restore();
    }
    function stroke(x, y, x1, y1, t, color) {
      ctx.strokeStyle = color;
      ctx.lineWidth = t;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x1, y1);
      ctx.stroke();
    }
    glow(0.79, -0.085, 0.49, 0.45, '#496982');
    glow(0.56, -0.068, 0.32, 0.24, '#406181');
    for (let j = 0; j < 420; j++) {
      const x = 0.25 + rand() * 0.8;
      glow(x, rand() * 0.29 - 0.35, 0.112 * rand(), 0.056 * rand(), rand() < 0.53 ? '#060a1280' : '#63748e35');
    }
    const roof = (x) => -0.142 - 0.255 * (x - 0.56) ** 2 * 2.4;
    for (let i = 0; i < 300; i++) {
      const x = i / 300;
      stroke(x, roof(x), x, 0.055, 0.004, '#080f19');
      if (i % 5 === 0) stroke(x, roof(x), x, 0.04, 0.001, '#1c2736');
    }
    for (let j = 0; j < 3000; j++) {
      const x = rand(),
        r = rand(),
        y = roof(x) * (0.11 + 0.79 * r);
      stroke(x, y, x + rand() * 0.003, y, 0.0004 + rand() * 0.001, rand() < 0.91 ? '#9abad144' : '#ff662a99');
    }
    for (let i = 0; i < 150; i++) {
      const x = i / 150;
      for (const r of [0.97, 0.74, 0.47, 0.22]) {
        const y = roof(x) * r,
          b = roof(x + 0.007) * r;
        stroke(x, y, x + 0.007, b, 0.013, '#0e151f');
        stroke(x, y, x + 0.007, b, 0.0011, r === 0.47 ? '#fa5323' : '#6d91b2');
      }
    }
    for (const x of [0.27, 0.345, 0.723, 0.877, 1.034]) {
      const y = roof(x) - 0.026,
        sz = 0.5 + x * 0.67;
      ctx.save();
      ctx.translate(x, y);
      ctx.scale(sz, sz);
      ctx.rotate((x - 0.46) * -0.7);
      stroke(0, 0.01, 0, 0.049, 0.006, '#070d14');
      ctx.fillStyle = '#090f16';
      ctx.fillRect(-0.049, -0.017, 0.098, 0.033);
      ctx.globalCompositeOperation = 'lighter';
      glow(0, 0, 0.165, 0.132, '#5987ae');
      glow(0, 0, 0.187, 0.027, '#447398');
      for (let k = -6; k <= 6; k++)
        for (let j = -1; j <= 1; j++) {
          const u = k * 0.0072,
            v = j * 0.0082;
          glow(u, v, 0.009, 0.01, '#acd7ffba');
          ctx.fillStyle = '#f4fbff';
          ctx.fillRect(u - 0.00275, v - 0.00245, 0.0055, 0.0049);
        }
      ctx.restore();
    }
    ctx.globalCompositeOperation = 'lighter';
    glow(0.49, -0.068, 0.33, 0.135, '#6089acb0');
    glow(0.65, -0.04, 0.23, 0.096, '#679cc5');
    glow(0.96, -0.044, 0.234, 0.123, '#fb3c06a1');
    for (let j = 0; j < 65; j++) {
      const x = 0.765 + rand() * 0.31,
        y = rand() * 0.116 - 0.085;
      const len = rand() * 0.24;
      stroke(
        x,
        y,
        x + len,
        y - len * (0.08 - y * 1.3),
        rand() ** 4 * 0.003 + 0.0003,
        rand() > 0.72 ? '#ffab53ac' : '#ff350899'
      );
    }
    for (let j = 0; j < 500; j++) {
      const x = 0.34 + rand() * 0.71,
        y = -(rand() ** 2) * 0.35;
      stroke(
        x,
        y,
        x + rand() ** 3 * 0.006,
        y - 0.0009,
        rand() ** 3 * 0.00155 + 0.00024,
        rand() > 0.34 ? '#ff6023bb' : '#acc4d675'
      );
    }
    ctx.globalCompositeOperation = 'source-over';
    const fade = ctx.createLinearGradient(0, -0.032, 0, 0.052);
    fade.addColorStop(0, '#080a0d00');
    fade.addColorStop(1, '#080a0d');
    ctx.fillStyle = fade;
    ctx.fillRect(0, -0.032, 1, 1);
  }
  // Additive flares aligned to each headlamp.
  const spot = document.createElement('canvas');
  spot.width = spot.height = 128;
  const brush = spot.getContext('2d'),
    gradient = brush.createRadialGradient(64, 64, 0, 64, 64, 64);
  for (const [t, a] of [
    [0, 1],
    [0.09, 0.65],
    [0.24, 0.29],
    [0.6, 0.075],
    [1, 0],
  ])
    gradient.addColorStop(t, 'rgba(173,225,255,' + a + ')');
  brush.fillStyle = gradient;
  brush.fillRect(0, 0, 128, 128);
  const map = new T.CanvasTexture(spot);
  const halo = new T.Mesh(
    new T.PlaneGeometry(3.4, 1.46),
    new T.MeshBasicMaterial({
      map,
      color: 0xff6e2e,
      transparent: true,
      blending: T.AdditiveBlending,
      depthWrite: false,
      opacity: 0.68,
    })
  );
  scene.add(halo);
  const lights = [];
  for (const s of [-1, 1])
    for (const flat of [false, true]) {
      const mat = new T.MeshBasicMaterial({
        map,
        transparent: true,
        blending: T.AdditiveBlending,
        depthWrite: false,
        opacity: flat ? 0.96 : 0.63,
      });
      const flare = new T.Mesh(new T.PlaneGeometry(flat ? 2.3 : 1.1, flat ? 0.09 : 0.77), mat);
      flare.position.set(-2.525, 0.583, s * 0.785);
      root.add(flare);
      lights.push(flare);
    }

  // Scene progress comes from native scroll. Interpolate framing and explode the chassis.
  // Reuse the renderer in the installation section. These views never share a viewport.
  let w,
    h,
    mobile,
    requested,
    x = 0,
    y = 0,
    progress = state.position,
    last = 0,
    start,
    studio;
  function size() {
    const host = state.profile ? profile : art;
    const switching = studio !== state.profile;
    state.resized = false;
    if (!switching && w === host.clientWidth && h === host.clientHeight && mobile === state.mobile) return;
    if (switching) {
      studio = state.profile;
      host.append(canvas);
      art.classList.toggle('mounted', !studio);
      uniforms.studio.value = studio ? 1 : 0;
      ball.visible = !studio;
      progress = state.position;
    }
    w = host.clientWidth;
    h = host.clientHeight;
    mobile = state.mobile;
    const pixelRatio = min(devicePixelRatio, 1.8, 1920 / w, 1650 / h);
    renderer.setPixelRatio(pixelRatio);
    renderer.setSize(w, h, false);
    const sw = Math.round(w * pixelRatio),
      sh = Math.round(h * pixelRatio);
    if (!studio && (sky.width !== sw || sky.height !== sh || sky.mobile !== mobile)) {
      stadium(sw, sh, mobile);
      sky.mobile = mobile;
    }
  }
  function render() {
    requested = false;
    if (!state.visible || state.paused) return;
    if (state.resized || studio !== state.profile) size();
    const diff = state.position - progress,
      now = performance.now();
    // Start at the still's exact pose, take one turn and settle back on it.
    // Skip it on deep links. A scroll during the turn blends into the next pose.
    if (start === undefined) start = state.position === 0 && !studio ? now : -Infinity;
    const intro = smooth(0, 1750, now - start);
    const drift = sin(intro * PI) * (1 - smooth(0, 0.75, progress));
    const dt = min(64, now - last);
    progress += diff * (1 - Math.exp(-dt / 64));
    last = now;
    x += (state.x - x) * (1 - Math.exp(-dt / 106));
    y += (state.y - y) * (1 - Math.exp(-dt / 106));
    if (!studio && (intro < 1 || abs(diff) > 0.001 || abs(state.x - x) + abs(state.y - y) > 0.001)) draw();
    else {
      x = state.x;
      y = state.y;
      progress = state.position;
    }
    const step = studio ? 0 : progress;
    const a = smooth(0.04, 0.95, step),
      b = smooth(1.03, 1.95, step);
    const spread = a - smooth(1.02, 1.59, step),
      canopyLift = smooth(0.08, 0.76, step) - smooth(1.19, 1.68, step),
      wingLift = smooth(0.13, 0.83, step) - smooth(1.11, 1.62, step),
      wheelOut = smooth(0.29, 0.93, step) - smooth(1.03, 1.45, step),
      launch = smooth(1.51, 1.98, step);
    const approach = smooth(0.04, 1, state.approach);
    const pullBack = sin(b * PI);
    const aimX = mobile ? 0.535 - 0.024 * a : 0.723 - 0.015 * a,
      aimY = mobile ? 0.752 - 0.035 * a : 0.617;
    const tilt = studio ? 0.15 + 0.11 * (1 - approach) : 0.202 + 0.318 * a + 0.54 * b + y * 0.055;
    const theta = studio
      ? 0.4 + 0.5 * (1 - approach)
      : 0.756 - 0.385 * a + 0.26 * b + x * 0.106 - 0.055 * drift;
    const span = studio
      ? 6.42
      : (mobile ? 5.79 : 9.48) +
        spread * (mobile ? 1.83 : 2.68) +
        b * (mobile ? 5.65 : 8.45) +
        pullBack * (mobile ? 0.72 : 1.04);
    const width = studio
      ? w
      : mobile
        ? min(w, h * (h < 601 ? 0.45 : 0.48))
        : min(w, h * (2.02 - 0.41 * spread));
    const distance = span * 2;
    const elevation = studio ? 0.74 : 0.61 + spread * 0.77 - b * 0.57;
    const target = new V(0, elevation, 0);
    camera.fov = (2 * Math.atan((h * span) / (width * distance * 2)) * 180) / PI;
    camera.position
      .set(-sin(theta) * cos(tilt), sin(tilt), cos(theta) * cos(tilt))
      .multiplyScalar(distance)
      .add(target);
    camera.lookAt(target);
    const left = studio ? 0 : (0.5 - aimX + 0.041 * pullBack) * w;
    const top = studio ? 0 : (0.5 - aimY) * h + (mobile ? 0 : (0.046 * a + 0.045 * b) * h);
    camera.setViewOffset(w, h, left, top, w, h);
    camera.updateProjectionMatrix();
    shell.position.y = 0.6 * spread;
    cabin.position.y = 2.13 * canopyLift;
    wing.position.set(0.37 * wingLift, 1.05 * wingLift, 0);
    for (const wheel of wheels) {
      wheel.position.z = Math.sign(wheel.position.z) * (0.963 + wheelOut * 0.96);
      wheel.rotation.z = studio ? approach * 5 : launch * 4.4 + drift * 0.5;
    }
    root.position.set(studio ? 2.3 * (1 - approach) : 3.75 * b - 2.02 * launch, 0, 0.72 * b);
    root.rotation.y = -0.282 * b;
    uniforms.yaw.value = root.rotation.y;
    for (const lamp of lights) {
      lamp.quaternion.copy(camera.quaternion);
      lamp.position.y = 0.583 + spread * 0.6;
      lamp.visible = b < 0.8;
    }
    const ballHeight = mobile ? min(2.69, 1.23 + (0.575 * h) / width) : min(2.78, 0.59 + (2.96 * h) / width);
    ball.position.set(
      -1.48 + 0.23 * drift - 0.89 * a - 0.32 * sin(a * PI) + 1.87 * b - 2.85 * launch,
      ballHeight * (1 - a) + 0.115 * drift + a * 3.49 - 2.78 * b + pullBack * 0.68,
      -0.12 + 0.49 * a - 1.34 * launch
    );
    ball.rotation.set(
      0.31 + progress * 1.37,
      0.25 + 2.42 * progress + x * 0.4,
      0.44 + launch * 4 + intro * PI * 2
    );
    tail.position.copy(ball.position);
    tail.rotation.y = -0.52;
    halo.position.copy(ball.position);
    halo.position.x += 0.56;
    halo.position.y += 0.19;
    halo.quaternion.copy(camera.quaternion);
    halo.material.opacity = 0.74 * (1 - a);
    tail.material.uniforms.fade.value = 0.83 * (1 - a);
    tail.visible = !studio && a < 1;
    halo.visible = tail.visible;
    wakes.forEach((wake, i) => {
      wake.position
        .set(1.56, 0.28, i ? 0.89 : -0.89)
        .applyQuaternion(root.quaternion)
        .add(root.position);
      wake.rotation.set(PI / 2, root.rotation.y, 0, 'YXZ');
      wake.scale.y = 1.7;
      wake.renderOrder = 1;
      wake.material.uniforms.fade.value = b * 0.84;
      wake.visible = b > 0;
    });
    uniforms.bx.value.copy(ball.position);
    uniforms.grid.value = spread;
    uniforms.wheelOut.value = wheelOut;
    uniforms.pitch.value = b;
    sky.style.opacity = studio ? 0 : 1 - a;
    renderer.render(scene, camera);
  }
  function draw() {
    if (!requested && state.visible && !state.paused) {
      requested = true;
      requestAnimationFrame(render);
    }
  }
  state.draw = draw;
  art.append(sky);
  canvas.addEventListener('webglcontextlost', () => {
    art.classList.add('lost');
    profile.classList.add('lost');
  });
  canvas.addEventListener('webglcontextrestored', () => {
    art.classList.remove('lost');
    profile.classList.remove('lost');
    draw();
  });
  render();
}
