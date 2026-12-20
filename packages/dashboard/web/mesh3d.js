// Robot meshes for the Arm card: a hand-written WebGL renderer (no libraries; works offline) drawn on a canvas
// under the card's 2D canvas, with the same orthographic camera as skeleton.js's SkeletonView (it reads the
// view's yaw, pitch and fit after each 2D draw), so the 2D overlay (grid, box, markers, labels) lines up.
// Meshes: /robot/meshes.json + meshes.bin from packages/deploy/tools/convert_robot_meshes.py, each in the frame
// of its URDF link. Lambert shading, depth test; drawn only when the 2D view redraws.

const VS = `
attribute vec3 aPos; attribute vec3 aNrm; attribute vec4 aCol;
uniform mat4 uView; uniform mat4 uModel;
varying vec3 vNrm; varying vec3 vCol;
void main() {
  vNrm = mat3(uModel) * aNrm;          // rigid model matrices: no inverse-transpose needed
  vCol = aCol.rgb;
  gl_Position = uView * uModel * vec4(aPos, 1.0);
}`;
const FS = `
precision mediump float;
uniform vec3 uLight;
varying vec3 vNrm; varying vec3 vCol;
void main() {
  vec3 n = normalize(vNrm);
  float d = abs(dot(n, uLight));       // two-sided: decimated meshes may have flipped faces
  gl_FragColor = vec4(vCol * (0.35 + 0.65 * d), 1.0);
}`;

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}

// row-major flat 4x4 (skeleton.js) -> column-major Float32Array (WebGL)
function colMajor(T) {
  return new Float32Array([T[0], T[4], T[8], T[12], T[1], T[5], T[9], T[13],
                           T[2], T[6], T[10], T[14], T[3], T[7], T[11], T[15]]);
}

export class MeshView {
  /** Returns null (caller keeps the line skeleton) if WebGL or 32-bit indices are unavailable. */
  static create(canvas2d, manifest, bin) {
    const gl3 = document.createElement("canvas");
    gl3.className = "skel-gl";
    const gl = gl3.getContext("webgl2", { antialias: true, alpha: true }) ||
               gl3.getContext("webgl", { antialias: true, alpha: true });
    if (!gl) return null;
    if (!(gl instanceof WebGL2RenderingContext) && !gl.getExtension("OES_element_index_uint")) return null;
    return new MeshView(canvas2d, gl3, gl, manifest, bin);
  }

  constructor(canvas2d, canvas, gl, manifest, bin) {
    this.canvas2d = canvas2d;
    this.canvas = canvas;
    this.gl = gl;
    canvas2d.parentElement.insertBefore(canvas, canvas2d);   // under the 2D overlay (CSS stacks them)
    canvas2d.classList.add("skel-over");
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, VS));
    gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    this.prog = p;
    this.loc = {
      pos: gl.getAttribLocation(p, "aPos"), nrm: gl.getAttribLocation(p, "aNrm"), col: gl.getAttribLocation(p, "aCol"),
      view: gl.getUniformLocation(p, "uView"), model: gl.getUniformLocation(p, "uModel"),
      light: gl.getUniformLocation(p, "uLight"),
    };
    this.meshes = {};
    this.triangles = 0;
    for (const [name, m] of Object.entries(manifest.meshes)) {
      const buf = (target, Arr, [off, n]) => {
        const b = gl.createBuffer();
        gl.bindBuffer(target, b);
        gl.bufferData(target, new Arr(bin, off, n), gl.STATIC_DRAW);
        return b;
      };
      this.meshes[name] = {
        pos: buf(gl.ARRAY_BUFFER, Float32Array, m.positions),
        nrm: buf(gl.ARRAY_BUFFER, Int8Array, m.normals),
        col: buf(gl.ARRAY_BUFFER, Uint8Array, m.colours),
        idx: buf(gl.ELEMENT_ARRAY_BUFFER, Uint32Array, m.indices),
        count: m.indices[1],
      };
      this.triangles += m.triangles;
    }
    this.lastMs = 0;
  }

  /** Draw `models` ([{mesh: name, T: row-major flat 4x4 world pose}]) with the camera of `view` (a SkeletonView
   * that has just drawn, so its w, h, mid and scale are current). */
  render(view, models) {
    const t0 = performance.now();
    const { gl, canvas } = this;
    const dpr = window.devicePixelRatio || 1;
    const w = view.w, h = view.h;
    if (!w || !h) return;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.useProgram(this.prog);

    // SkeletonView's projection: u = c x + s y (screen right), y1 = -s x + c y (away from the viewer),
    // v = sp y1 + cp z (screen up; pitch > 0 looks down), depth = cp y1 - sp z (larger = further)
    const c = Math.cos(view.yaw), s = Math.sin(view.yaw), cp = Math.cos(view.pitch), sp = Math.sin(view.pitch);
    const kx = 2 * view.scale / w, ky = 2 * view.scale / h, kz = 1 / 3;   // depth range +-3 m
    const V = [kx * c, kx * s, 0, -kx * view.mid[0],
               ky * sp * -s, ky * sp * c, ky * cp, -ky * view.mid[1],
               kz * cp * -s, kz * cp * c, kz * -sp, 0,
               0, 0, 0, 1];
    gl.uniformMatrix4fv(this.loc.view, false, colMajor(V));
    // light from the viewer, a little from above and the right
    const fwd = [cp * -s, cp * c, -sp], right = [c, s, 0];
    const L = [-fwd[0] + 0.3 * right[0], -fwd[1] + 0.3 * right[1], -fwd[2] + 0.5];
    const n = Math.hypot(...L);
    gl.uniform3f(this.loc.light, L[0] / n, L[1] / n, L[2] / n);

    for (const { mesh, T } of models) {
      const m = this.meshes[mesh];
      if (!m || !T) continue;
      gl.uniformMatrix4fv(this.loc.model, false, colMajor(T));
      gl.bindBuffer(gl.ARRAY_BUFFER, m.pos);
      gl.enableVertexAttribArray(this.loc.pos);
      gl.vertexAttribPointer(this.loc.pos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, m.nrm);
      gl.enableVertexAttribArray(this.loc.nrm);
      gl.vertexAttribPointer(this.loc.nrm, 4, gl.BYTE, true, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, m.col);
      gl.enableVertexAttribArray(this.loc.col);
      gl.vertexAttribPointer(this.loc.col, 4, gl.UNSIGNED_BYTE, true, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.idx);
      gl.drawElements(gl.TRIANGLES, m.count, gl.UNSIGNED_INT, 0);
    }
    gl.finish();   // so lastMs measures the GPU work too (a few ms at most; only on redraws)
    this.lastMs = performance.now() - t0;
    this.canvas2d.dataset.meshMs = this.lastMs.toFixed(2);   // for checks (headless Chrome)
    this.canvas2d.dataset.meshTriangles = String(this.triangles);
  }
}

/** Fetch the converted meshes (/robot/meshes.json + .bin); null if they are not there. */
export async function loadRobotMeshes() {
  try {
    const [mj, mb] = await Promise.all([fetch("/robot/meshes.json"), fetch("/robot/meshes.bin")]);
    if (!mj.ok || !mb.ok) return null;
    return { manifest: await mj.json(), bin: await mb.arrayBuffer() };
  } catch {
    return null;
  }
}
