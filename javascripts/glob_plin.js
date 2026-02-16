// import { mat4, vec3 } from './wgpu-matrix.js'
import { mat4, vec3 } from './glob_plin_matrix.js'

export class AvionGlobSfera extends HTMLElement {
  constructor() {
    super()
    this.attachShadow({ mode: 'open' })
    this.shadowRoot.innerHTML = `
      <canvas id="gpu-canvas" style="width:100%;height:100%;display:block;"></canvas>
    `
  }

  async connectedCallback() {
    await this.init()
  }

  async init() {
    this.canvas = this.shadowRoot.getElementById('gpu-canvas')
    if (!navigator.gpu) return

    await this.setupGPU()

    // Încărcăm cele TREI modele
    this.globParts = await this.loadModel('./images/map3.gltf')
    this.avionParts = await this.loadModel('./images/avion_comprim.gltf')
    this.sferaParts = await this.loadModel('./images/sfera_extins.gltf')

    this.setupScene()
    requestAnimationFrame((t) => this.render(t))
  }

  /* ================= GPU SETUP ================= */

  async setupGPU() {
    const adapter = await navigator.gpu.requestAdapter()
    this.device = await adapter.requestDevice()
    this.context = this.canvas.getContext('webgpu')
    this.format = navigator.gpu.getPreferredCanvasFormat()

    const dpr = window.devicePixelRatio || 1
    const width = this.canvas.clientWidth * dpr
    const height = this.canvas.clientHeight * dpr
    this.canvas.width = width
    this.canvas.height = height

    this.context.configure({
      device: this.device,
      format: this.format,
      alphaMode: 'premultiplied',
    })

    this.msaaTexture = this.device.createTexture({
      size: [width, height],
      sampleCount: 4,
      format: this.format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    })
    this.depthTexture = this.device.createTexture({
      size: [width, height],
      sampleCount: 4,
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    })

    this.createPipeline()
  }

  createPipeline() {
    const shaderModule = this.device.createShaderModule({
      code: `
        struct Global { vp : mat4x4f, lightDir : vec4f }
        struct Object { model : mat4x4f, color : vec4f }
        @group(0) @binding(0) var<uniform> global : Global;
        @group(1) @binding(0) var<uniform> obj : Object;

        struct VSOut { @builtin(position) pos : vec4f, @location(0) color : vec4f }

        @vertex
        fn vs_main(@location(0) pos : vec3f, @location(1) normal : vec3f) -> VSOut {
          var out : VSOut;
          let worldPos = obj.model * vec4f(pos, 1.0);
          out.pos = global.vp * worldPos;
          let n = normalize((obj.model * vec4f(normal, 0.0)).xyz);
          let l = normalize(global.lightDir.xyz);
          let intensity = 0.7 + max(dot(n, l), 0.0) * 0.3;
          out.color = vec4f(obj.color.rgb * intensity, 1.0);
          return out;
        }
        @fragment
        fn fs_main(@location(0) color : vec4f) -> @location(0) vec4f { return color; }
      `,
    })

    this.pipeline = this.device.createRenderPipeline({
      layout: 'auto',
      multisample: { count: 4 },
      vertex: {
        module: shaderModule,
        entryPoint: 'vs_main',
        buffers: [
          {
            arrayStride: 24,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },
              { shaderLocation: 1, offset: 12, format: 'float32x3' },
            ],
          },
        ],
      },
      fragment: {
        module: shaderModule,
        entryPoint: 'fs_main',
        targets: [{ format: this.format }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      depthStencil: {
        format: 'depth24plus',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
    })

    // Buffere Uniforme pentru 3 obiecte
    this.globalBuf = this.createUBuffer(80)
    this.globObjBuf = this.createUBuffer(80)
    this.avionObjBuf = this.createUBuffer(80)
    this.sferaObjBuf = this.createUBuffer(80)

    // Bind Groups
    this.globalBG = this.createBG(0, this.globalBuf)
    this.globBG = this.createBG(1, this.globObjBuf)
    this.avionBG = this.createBG(1, this.avionObjBuf)
    this.sferaBG = this.createBG(1, this.sferaObjBuf)
  }

  createUBuffer(size) {
    return this.device.createBuffer({
      size,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
  }
  createBG(group, buf) {
    return this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(group),
      entries: [{ binding: 0, resource: { buffer: buf } }],
    })
  }

  async loadModel(url) {
    const gltf = await (await fetch(url)).json()
    const folder = url.substring(0, url.lastIndexOf('/') + 1)
    const bin = await (await fetch(folder + gltf.buffers[0].uri)).arrayBuffer()
    const parts = []

    gltf.meshes.forEach((mesh) => {
      mesh.primitives.forEach((p) => {
        const posAcc = gltf.accessors[p.attributes.POSITION]
        const norAcc = gltf.accessors[p.attributes.NORMAL]
        const posData = new Float32Array(
          bin,
          (gltf.bufferViews[posAcc.bufferView].byteOffset || 0) +
            (posAcc.byteOffset || 0),
          posAcc.count * 3
        )
        const norData = new Float32Array(
          bin,
          (gltf.bufferViews[norAcc.bufferView].byteOffset || 0) +
            (norAcc.byteOffset || 0),
          norAcc.count * 3
        )
        const vertexData = new Float32Array(posAcc.count * 6)
        for (let i = 0; i < posAcc.count; i++) {
          vertexData.set(posData.subarray(i * 3, i * 3 + 3), i * 6)
          vertexData.set(norData.subarray(i * 3, i * 3 + 3), i * 6 + 3)
        }
        const vBuf = this.device.createBuffer({
          size: vertexData.byteLength,
          usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        })
        this.device.queue.writeBuffer(vBuf, 0, vertexData)

        const indAcc = gltf.accessors[p.indices]
        const indView = gltf.bufferViews[indAcc.bufferView]
        const indexFormat = indAcc.componentType === 5125 ? 'uint32' : 'uint16'
        const byteLen = indAcc.count * (indexFormat === 'uint32' ? 4 : 2)
        const alignedLen = (byteLen + 3) & ~3
        const iBuf = this.device.createBuffer({
          size: alignedLen,
          usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
        })
        const paddedData = new Uint8Array(alignedLen)
        paddedData.set(
          new Uint8Array(
            bin,
            (indView.byteOffset || 0) + (indAcc.byteOffset || 0),
            byteLen
          )
        )
        this.device.queue.writeBuffer(iBuf, 0, paddedData)

        parts.push({ vBuf, iBuf, count: indAcc.count, indexFormat })
      })
    })
    return parts
  }

  setupScene() {
    const eye = vec3.fromValues(0, 10, 24)
    const view = mat4.lookAt(eye, [0, 0, 0], [0, 1, 0])
    const proj = mat4.perspective(
      Math.PI / 4,
      this.canvas.width / this.canvas.height,
      0.1,
      200
    )
    this.vp = mat4.multiply(proj, view)
    this.device.queue.writeBuffer(this.globalBuf, 0, this.vp)
    this.device.queue.writeBuffer(
      this.globalBuf,
      64,
      new Float32Array([1, 2, 1, 0])
    )
    this.avionCorrection = mat4.rotationX(Math.PI / 2)
    this.tempMat = mat4.create()
  }

  render = (time) => {
    const orbitAngle = -time * 0.0006
    const globeRotation = time * 0.0001

    // 1. Glob cu Hartă (Scalat și Animat)
    const scaleFactor = 5
    let globMat = mat4.multiply(
      mat4.rotationX(-Math.PI / 10),
      mat4.rotationY(globeRotation)
    )
    globMat = mat4.multiply(
      globMat,
      mat4.scaling([scaleFactor, scaleFactor, scaleFactor])
    )
    this.device.queue.writeBuffer(this.globObjBuf, 0, globMat)
    this.device.queue.writeBuffer(
      this.globObjBuf,
      64,
      new Float32Array([0.86, 1, 1, 1])
    )

    // 2. Sfera Statică (Nucleul - Scalat puțin mai mic decât harta ca să nu se suprapună urât)
    let sferaMat = mat4.rotationX(-Math.PI / 2)
    sferaMat = mat4.multiply(sferaMat, mat4.scaling([5.1, 5.1, 5.1]))
    this.device.queue.writeBuffer(this.sferaObjBuf, 0, sferaMat)
    this.device.queue.writeBuffer(
      this.sferaObjBuf,
      64,
      new Float32Array([0.2, 0.9, 0.9, 1])
    )

    // 3. Avion (Orbită)
    const x = Math.cos(orbitAngle) * 8
    const z = Math.sin(orbitAngle) * 8
    mat4.translation([x, 2, z], this.tempMat)
    mat4.rotateY(this.tempMat, -orbitAngle + Math.PI, this.tempMat)
    mat4.multiply(this.tempMat, this.avionCorrection, this.tempMat)
    this.device.queue.writeBuffer(this.avionObjBuf, 0, this.tempMat)
    this.device.queue.writeBuffer(
      this.avionObjBuf,
      64,
      new Float32Array([0.86, 1, 1, 1])
    )

    const encoder = this.device.createCommandEncoder()
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.msaaTexture.createView(),
          resolveTarget: this.context.getCurrentTexture().createView(),
          clearValue: { r: 0.2, g: 0.8, b: 0.8, a: 1 },
          loadOp: 'clear',
          storeOp: 'discard',
        },
      ],
      depthStencilAttachment: {
        view: this.depthTexture.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'discard',
      },
    })

    pass.setPipeline(this.pipeline)
    pass.setBindGroup(0, this.globalBG)

    // Desenăm cele 3 obiecte
    const draw = (parts, bg) => {
      pass.setBindGroup(1, bg)
      for (const p of parts) {
        pass.setVertexBuffer(0, p.vBuf)
        pass.setIndexBuffer(p.iBuf, p.indexFormat)
        pass.drawIndexed(p.count)
      }
    }

    draw(this.sferaParts, this.sferaBG)
    draw(this.globParts, this.globBG)
    draw(this.avionParts, this.avionBG)

    pass.end()
    this.device.queue.submit([encoder.finish()])
    requestAnimationFrame(this.render)
  }
}

customElements.define('avion-glob-sfera', AvionGlobSfera)
