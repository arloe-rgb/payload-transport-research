// All positions here are display geometry in the replay's X-Z plane.
const PAYLOAD_DEPTH = 0.8; // m, visual only
const MIN_DIRECTION_FORCE = 0.025; // N, visual only
const UAV_COLORS = [0x008477, 0xc66b29, 0x616bc4, 0xb34e8a, 0x6f8b25, 0x197eac];
const ACTUAL_PATH = {color: 0x38ddf3, width: 3.5};
const REFERENCE_PATH = {color: 0xffad55, width: 7.5, dash: 0.24, gap: 0.16};

function isReplayPosition(point) {
  return Array.isArray(point) && point.length === 2 && point.every(Number.isFinite);
}

class ReplayScene {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new ThreeReplay.WebGLRenderer({canvas, antialias: true, alpha: false});
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = ThreeReplay.PCFShadowMap;
    this.scene = new ThreeReplay.Scene();
    this.scene.background = new ThreeReplay.Color(0x222c38);
    this.scene.add(new ThreeReplay.HemisphereLight(0xf6fbff, 0x718189, 2.15));
    this.sun = new ThreeReplay.DirectionalLight(0xfff6e9, 2.4);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(1024, 1024);
    this.sun.shadow.normalBias = 0.035;
    this.scene.add(this.sun, this.sun.target);
    this.world = new ThreeReplay.Group();
    this.scene.add(this.world);
    this.center = new ThreeReplay.Vector3();
    this.lastFollow = new ThreeReplay.Vector3();
    this.scratch = new ThreeReplay.Vector3();
    this.inverseCamera = new ThreeReplay.Quaternion();
    this.axesCanvas = document.getElementById("camera-axes");
    this.axesContext = this.axesCanvas.getContext("2d");
    this.view = "perspective";
    this.follow = false;
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas);
  }

  mesh(geometry, material, parent, x = 0, y = 0, z = 0) {
    const mesh = new ThreeReplay.Mesh(geometry, material);
    mesh.position.set(x, y, z);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    parent.add(mesh);
    return mesh;
  }

  label(text, color, size) {
    const bitmap = document.createElement("canvas");
    bitmap.width = 192;
    bitmap.height = 64;
    const ctx = bitmap.getContext("2d");
    ctx.font = "600 38px system-ui";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineWidth = 8;
    ctx.strokeStyle = "#f5fafc";
    ctx.strokeText(text, 96, 33);
    ctx.fillStyle = color;
    ctx.fillText(text, 96, 33);
    const map = new ThreeReplay.CanvasTexture(bitmap);
    map.colorSpace = ThreeReplay.SRGBColorSpace;
    const sprite = new ThreeReplay.Sprite(new ThreeReplay.SpriteMaterial({
      map, transparent: true, depthWrite: false,
    }));
    sprite.scale.set(size, size / 3, 1);
    return sprite;
  }

  load(replay) {
    const geometries = new Set(), materials = new Set();
    this.world.traverse((object) => {
      if (object.geometry) geometries.add(object.geometry);
      if (object.material) materials.add(object.material);
    });
    for (const geometry of geometries) geometry.dispose();
    for (const material of materials) {
      material.map?.dispose();
      material.dispose();
    }
    this.world.clear();
    this.replay = replay;
    const positionHistory = (rows) => Array.isArray(rows) && rows.length === replay.time.length ? rows : undefined;
    this.attachmentPositions = positionHistory(replay.attachment_positions);
    this.uavPositions = positionHistory(replay.uav_positions);
    const {width, height, attachments} = replay.payload;
    const solid = new ThreeReplay.MeshStandardMaterial({color: 0xa283c1, roughness: 0.62});
    const trim = new ThreeReplay.MeshStandardMaterial({color: 0xc2afd9, roughness: 0.43, metalness: 0.24});
    const box = new ThreeReplay.BoxGeometry(width, PAYLOAD_DEPTH, height);
    this.payload = new ThreeReplay.Group();
    this.world.add(this.payload);
    this.mesh(box, solid, this.payload).renderOrder = 1;
    for (const x of [-width * 0.37, width * 0.37]) {
      this.mesh(new ThreeReplay.BoxGeometry(width * 0.055, PAYLOAD_DEPTH + 0.025, height + 0.025), trim, this.payload, x).renderOrder = 2;
    }
    const edges = new ThreeReplay.LineSegments(new ThreeReplay.EdgesGeometry(box),
      new ThreeReplay.LineBasicMaterial({color: 0xe6d9f3, transparent: true, depthWrite: false}));
    edges.renderOrder = 3;
    this.payload.add(edges);
    this.payloadMaterials = {solid, trim, edges: edges.material};

    const marker = new ThreeReplay.SphereGeometry(Math.min(width, height) * 0.047, 16, 10);
    const markerOptions = {transparent: true, depthTest: false, depthWrite: false};
    const centerMaterial = new ThreeReplay.MeshBasicMaterial({color: 0xfff1bd, ...markerOptions});
    const com = this.mesh(marker, centerMaterial, this.payload);
    com.castShadow = false;
    com.renderOrder = 4;
    const centerRing = this.mesh(new ThreeReplay.RingGeometry(height * 0.07, height * 0.085, 28),
      new ThreeReplay.MeshBasicMaterial({color: 0xfff1bd, side: ThreeReplay.DoubleSide, ...markerOptions}),
      this.payload);
    centerRing.rotation.x = Math.PI / 2;
    centerRing.castShadow = false;
    centerRing.renderOrder = 4;

    this.ghost = new ThreeReplay.Mesh(box, new ThreeReplay.MeshBasicMaterial({
      color: 0xf3ac49, opacity: 0.14, transparent: true, depthWrite: false,
    }));
    this.ghost.add(new ThreeReplay.LineSegments(new ThreeReplay.EdgesGeometry(box),
      new ThreeReplay.LineBasicMaterial({color: 0xffad55, transparent: true, opacity: 0.7, depthWrite: false})));
    this.world.add(this.ghost);

    this.drones = attachments.map((_, i) => {
      const tint = UAV_COLORS[i % UAV_COLORS.length];
      const markerMaterial = new ThreeReplay.MeshBasicMaterial({color: tint, ...markerOptions});
      const attachment = this.mesh(marker, markerMaterial, this.world);
      attachment.castShadow = false;
      attachment.renderOrder = 4;
      return {...this.quadrotor(tint, i), attachment};
    });

    this.directions = undefined;
    if (!this.uavPositions) {
      const lastDirection = attachments.map(() => Math.PI / 2);
      // Store fallback directions so seeking backwards gives the same picture.
      this.directions = replay.u.map((row) => lastDirection.map((angle, i) => {
        const fx = row[2 * i], fz = row[2 * i + 1];
        if (Math.hypot(fx, fz) <= MIN_DIRECTION_FORCE) return angle;
        const raw = Math.atan2(fz, fx);
        const delta = Math.atan2(Math.sin(raw - angle), Math.cos(raw - angle));
        lastDirection[i] = angle + delta;
        return lastDirection[i];
      }));
    }

    const bounds = new ThreeReplay.Box3();
    const point = new ThreeReplay.Vector3();
    for (const history of [replay.state, replay.reference]) {
      for (const [x, z] of history) bounds.expandByPoint(point.set(x, 0, z));
    }
    let reach = Math.hypot(width, height) / 2;
    for (const [x, z] of attachments) reach = Math.max(reach, Math.hypot(x, z));
    bounds.min.addScalar(-reach);
    bounds.max.addScalar(reach);
    const positionBounds = new ThreeReplay.Box3();
    for (const history of [this.attachmentPositions, this.uavPositions]) {
      for (const row of history ?? []) {
        if (!Array.isArray(row)) continue;
        for (const position of row) {
          if (isReplayPosition(position)) positionBounds.expandByPoint(point.set(position[0], 0, position[1]));
        }
      }
    }
    if (!positionBounds.isEmpty()) bounds.union(positionBounds.expandByScalar(0.75));
    if (!this.uavPositions) bounds.max.z += 2.3;
    bounds.getCenter(this.center);
    this.span = Math.max(bounds.max.x - bounds.min.x, bounds.max.z - bounds.min.z, 4);
    this.makeEnvironment(bounds.min.z - 0.32);
    this.actual = new TrajectoryLine(replay.state, ACTUAL_PATH);
    this.reference = new TrajectoryLine(replay.reference, REFERENCE_PATH);
    this.trailTip = new TrajectoryLine([[0, 0], [0, 0]], ACTUAL_PATH);
    const {segmentStart, segmentEnd} = this.trailTip.geometry.attributes;
    segmentStart.setUsage(ThreeReplay.DynamicDrawUsage);
    segmentEnd.setUsage(ThreeReplay.DynamicDrawUsage);
    this.actual.geometry.instanceCount = this.trailTip.geometry.instanceCount = 0;
    // Keep the wider reference dashes visible at the edges of overlapping paths.
    this.reference.renderOrder = 1;
    this.actual.renderOrder = this.trailTip.renderOrder = 2;
    this.world.add(this.reference, this.actual, this.trailTip);
    this.setView(this.view);
  }

  quadrotor(tint, index) {
    const {Group, MeshStandardMaterial, BoxGeometry, CylinderGeometry, SphereGeometry} = ThreeReplay;
    const model = new Group();
    this.world.add(model);
    const carbon = new MeshStandardMaterial({color: 0x222c32, roughness: 0.65, metalness: 0.23});
    const shell = new MeshStandardMaterial({color: 0xcbd7da, roughness: 0.44, metalness: 0.19});
    const accent = new MeshStandardMaterial({color: tint, roughness: 0.42});
    const rotor = new MeshStandardMaterial({color: 0x485c66, roughness: 0.56});
    const body = this.mesh(new SphereGeometry(1, 16, 10), shell, model, 0, 0, 0.06);
    body.scale.set(0.24, 0.18, 0.096);
    this.mesh(new BoxGeometry(0.36, 0.24, 0.10), carbon, model);
    this.mesh(new BoxGeometry(0.15, 0.22, 0.033), accent, model, 0, -0.04, 0.15);
    this.mesh(new BoxGeometry(0.10, 0.09, 0.06), carbon, model, 0, -0.17, 0.026);
    const props = [];
    const armLength = 0.39;
    for (const sx of [-1, 1]) {
      for (const sy of [-1, 1]) {
        const x = sx * 0.28, y = sy * 0.28;
        const arm = this.mesh(new BoxGeometry(armLength, 0.055, 0.045), carbon, model, x / 2, y / 2, 0.02);
        arm.rotation.z = Math.atan2(y, x);
        const motor = this.mesh(new CylinderGeometry(0.064, 0.071, 0.08, 12), accent, model, x, y, 0.065);
        motor.rotation.x = Math.PI / 2;
        const propeller = new Group();
        propeller.position.set(x, y, 0.12);
        model.add(propeller);
        for (const side of [-1, 1]) {
          const blade = this.mesh(new SphereGeometry(1, 10, 6), rotor, propeller, side * 0.072, side * 0.014, 0);
          blade.scale.set(0.080, 0.022, 0.009);
          blade.rotation.z = 0.18;
        }
        const hub = this.mesh(new CylinderGeometry(0.026, 0.026, 0.026, 10), carbon, propeller);
        hub.rotation.x = Math.PI / 2;
        props.push(propeller);
      }
    }
    for (const x of [-0.15, 0.15]) {
      this.mesh(new BoxGeometry(0.037, 0.40, 0.033), carbon, model, x, 0, -0.15);
      for (const y of [-0.12, 0.12]) {
        this.mesh(new BoxGeometry(0.032, 0.032, 0.12), carbon, model, x, y, -0.086);
      }
    }
    const label = this.label(`UAV ${index + 1}`, "#223844", 1.12);
    label.position.z = index % 2 ? 0.57 : 0.32;
    model.add(label);
    const cable = new ThreeReplay.Line(
      new ThreeReplay.BufferGeometry().setAttribute("position", new ThreeReplay.BufferAttribute(new Float32Array(6), 3)),
      new ThreeReplay.LineBasicMaterial({color: tint}),
    );
    cable.geometry.attributes.position.setUsage(ThreeReplay.DynamicDrawUsage);
    cable.frustumCulled = false;
    const arrow = new ThreeReplay.ArrowHelper(new ThreeReplay.Vector3(0, 0, 1), new ThreeReplay.Vector3(), 1, tint);
    this.world.add(cable, arrow);
    return {model, props, label, cable, arrow};
  }

  makeEnvironment(groundZ) {
    const size = Math.ceil(Math.max(18, this.span * 2.7) / 2) * 2;
    const floor = this.mesh(new ThreeReplay.PlaneGeometry(size, size),
      new ThreeReplay.MeshStandardMaterial({color: 0x293340, roughness: 1}),
      this.world, this.center.x, 0, groundZ);
    floor.castShadow = false;
    const grid = new ThreeReplay.GridHelper(size, size, 0x526171, 0x414e5e);
    grid.rotation.x = Math.PI / 2;
    grid.position.set(this.center.x, 0, groundZ + 0.005);
    this.world.add(grid);
    const origin = new ThreeReplay.Vector3();
    const axes = [
      ["X", new ThreeReplay.Vector3(1, 0, 0), "#ac4240"],
      ["Y", new ThreeReplay.Vector3(0, 1, 0), "#4265b4"],
      ["Z", new ThreeReplay.Vector3(0, 0, 1), "#277b50"],
    ];
    for (const [text, direction, color] of axes) {
      const axisOrigin = origin.clone().addScaledVector(direction, -0.20);
      const axis = new ThreeReplay.ArrowHelper(direction, axisOrigin, 1.25, color, 0.14, 0.08);
      const label = this.label(text, color, 0.67);
      label.position.copy(direction).multiplyScalar(1.23);
      this.world.add(axis, label);
    }

    const span = this.span * 0.9;
    this.sun.position.copy(this.center).add(new ThreeReplay.Vector3(-span * 0.6, -span * 0.55, span * 1.65));
    this.sun.target.position.copy(this.center);
    Object.assign(this.sun.shadow.camera, {left: -span, right: span, top: span, bottom: -span, near: 0.1, far: span * 5});
    this.sun.shadow.camera.updateProjectionMatrix();
  }

  setPayloadOpacity(opacity) {
    const {solid, trim, edges} = this.payloadMaterials;
    solid.opacity = opacity;
    trim.opacity = edges.opacity = opacity + (1 - opacity) * 0.25;
    const transparent = opacity < 1;
    for (const material of [solid, trim]) {
      if (material.transparent !== transparent) {
        material.transparent = transparent;
        material.depthWrite = !transparent;
        material.needsUpdate = true;
      }
    }
  }

  setView(view) {
    this.view = view;
    if (!this.replay) return;
    this.controls?.dispose();
    const perspective = view === "perspective";
    this.camera = perspective
      ? new ThreeReplay.PerspectiveCamera(38, 1, 0.04, this.span * 30)
      : new ThreeReplay.OrthographicCamera(-1, 1, 1, -1, 0.04, this.span * 30);
    // The top view looks along -Z, so +Y defines the screen's vertical axis there.
    this.camera.up.set(0, view === "top" ? 1 : 0, view === "top" ? 0 : 1);
    const direction = {
      perspective: [0.62, -1, 0.62],
      front: [0, -1, 0],
      side: [1, 0, 0],
      top: [0, 0, 1],
    }[view];
    const target = this.follow ? this.payload.position : this.center;
    const distance = this.span * (perspective ? 1.42 : 2);
    this.camera.position.copy(target).addScaledVector(new ThreeReplay.Vector3(...direction).normalize(), distance);
    this.controls = new ThreeReplay.OrbitControls(this.camera, this.canvas);
    this.controls.target.copy(target);
    this.controls.minDistance = 0.5;
    this.controls.maxDistance = this.span * 8;
    this.controls.minZoom = 0.2;
    this.controls.maxZoom = 12;
    this.controls.update();
    this.controls.addEventListener("change", () => this.render());
    this.lastFollow.copy(this.payload.position);
    this.resize();
  }

  setFollow(follow) {
    this.follow = follow;
    if (this.replay) this.setView(this.view);
  }

  resize() {
    const {width, height} = this.canvas.getBoundingClientRect();
    if (!width || !height) return;
    this.renderer.setSize(width, height, false);
    if (!this.camera) return;
    for (const path of [this.actual, this.reference, this.trailTip]) path.setResolution(width, height);
    const aspect = width / height;
    if (this.camera.isPerspectiveCamera) {
      this.camera.aspect = aspect;
      this.camera.fov = ThreeReplay.MathUtils.radToDeg(2 * Math.atan(Math.tan(38 * Math.PI / 360) / Math.min(aspect, 1)));
    } else {
      const half = this.span * 0.56 / Math.min(aspect, 1);
      Object.assign(this.camera, {left: -half * aspect, right: half * aspect, top: half, bottom: -half});
    }
    this.camera.updateProjectionMatrix();
    this.render();
  }

  samplePosition(history, uavIndex, index, next, fraction) {
    const start = history?.[index]?.[uavIndex];
    if (!isReplayPosition(start)) return undefined;
    if (fraction === 0) return start;
    const end = history[next]?.[uavIndex];
    if (!isReplayPosition(end)) return undefined;
    return start.map((coordinate, axis) => coordinate + fraction * (end[axis] - coordinate));
  }

  update({pose, reference, forces, index, fraction, time, visible, cableLength, arrowScale, payloadOpacity = 0.65}) {
    const [x, z, theta] = pose;
    this.payload.position.set(x, 0, z);
    this.payload.rotation.y = -theta;
    this.setPayloadOpacity(payloadOpacity);
    this.ghost.position.set(reference[0], 0, reference[1]);
    this.ghost.rotation.y = -reference[2];
    this.ghost.visible = this.reference.visible = visible.reference;
    this.actual.visible = this.trailTip.visible = visible.actual;
    this.actual.geometry.instanceCount = index;
    const [sampleX, sampleZ] = this.replay.state[index];
    this.trailTip.setTip(sampleX, sampleZ, x, z);

    const cos = Math.cos(theta), sin = Math.sin(theta);
    const direction = this.scratch;
    const next = Math.min(index + 1, this.replay.time.length - 1);
    this.replay.payload.attachments.forEach(([bx, bz], i) => {
      const {model, props, label, cable, arrow, attachment} = this.drones[i];
      const [ax, az] = this.samplePosition(this.attachmentPositions, i, index, next, fraction)
        ?? [x + cos * bx - sin * bz, z + sin * bx + cos * bz];
      attachment.position.set(ax, 0, az);
      const fx = forces[2 * i], fz = forces[2 * i + 1];
      const norm = Math.hypot(fx, fz);
      let uavPosition;
      if (this.uavPositions) {
        uavPosition = this.samplePosition(this.uavPositions, i, index, next, fraction);
      } else {
        const held = this.directions[index][i];
        const fallback = held + fraction * (this.directions[next][i] - held);
        let angle = fallback;
        if (norm > MIN_DIRECTION_FORCE) {
          const raw = Math.atan2(fz, fx);
          const delta = Math.atan2(Math.sin(raw - fallback), Math.cos(raw - fallback));
          const blend = Math.min(1, (norm - MIN_DIRECTION_FORCE) / MIN_DIRECTION_FORCE);
          angle += blend * delta;
        }
        uavPosition = [ax + cableLength * Math.cos(angle), az + cableLength * Math.sin(angle)];
      }
      model.visible = uavPosition !== undefined;
      label.visible = visible.labels;
      cable.visible = visible.cables && model.visible;
      if (uavPosition) {
        const [ux, uz] = uavPosition;
        model.position.set(ux, 0, uz);
        props.forEach((prop, j) => { prop.rotation.z = (j % 2 ? -1 : 1) * time * 38 + j; });
        const points = cable.geometry.attributes.position;
        points.setXYZ(0, ax, 0, az);
        points.setXYZ(1, ux, 0, this.uavPositions ? uz : uz - 0.15);
        points.needsUpdate = true;
      }
      arrow.visible = visible.forces && norm > 1e-8;
      if (arrow.visible) {
        arrow.position.set(ax, 0, az);
        direction.set(fx / norm, 0, fz / norm);
        arrow.setDirection(direction);
        const length = arrowScale * norm;
        const head = Math.min(0.19, length * 0.38);
        arrow.setLength(length, head, head * 0.68);
      }
    });
    if (this.follow) {
      const delta = direction.copy(this.payload.position).sub(this.lastFollow);
      this.camera.position.add(delta);
      this.controls.target.add(delta);
      this.lastFollow.copy(this.payload.position);
    }
    this.render();
  }

  render() {
    if (!this.camera) return;
    this.renderer.render(this.scene, this.camera);
    this.drawAxes();
  }

  drawAxes() {
    const ctx = this.axesContext;
    const center = this.axesCanvas.width / 2;
    ctx.clearRect(0, 0, this.axesCanvas.width, this.axesCanvas.height);
    ctx.beginPath();
    ctx.arc(center, center, 64, 0, Math.PI * 2);
    ctx.fillStyle = "#f7fafbe8";
    ctx.fill();
    ctx.font = "600 24px system-ui";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineWidth = 4;
    const inverse = this.inverseCamera.copy(this.camera.quaternion).invert();
    const axes = [
      ["X", "#ac4240", 1, 0, 0],
      ["Y", "#4265b4", 0, 1, 0],
      ["Z", "#277b50", 0, 0, 1],
    ];
    for (const [label, color, x, y, z] of axes) {
      const v = this.scratch.set(x, y, z).applyQuaternion(inverse);
      const endX = center + v.x * 39, endY = center - v.y * 39;
      ctx.fillStyle = ctx.strokeStyle = color;
      ctx.beginPath();
      ctx.moveTo(center, center);
      ctx.lineTo(endX, endY);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(endX, endY, 3.6, 0, Math.PI * 2);
      ctx.fill();
      if (Math.hypot(v.x, v.y) < 0.15) ctx.fillText(label, center + 12, center + 15);
      else ctx.fillText(label, center + v.x * 54, center - v.y * 54);
    }
  }
}

// Draw each replay segment as a screen-space quad to keep its width across camera views.
class TrajectoryLine extends ThreeReplay.Mesh {
  constructor(states, {color, width, dash = 0, gap = 0}) {
    const count = states.length - 1;
    const geometry = new ThreeReplay.InstancedBufferGeometry();
    geometry.setAttribute("position", new ThreeReplay.Float32BufferAttribute([
      0, -1, 0, 0, 1, 0, 1, -1, 0, 1, 1, 0,
    ], 3));
    geometry.setIndex([0, 2, 1, 2, 3, 1]);
    const starts = new ThreeReplay.InstancedBufferAttribute(new Float32Array(count * 3), 3);
    const ends = new ThreeReplay.InstancedBufferAttribute(new Float32Array(count * 3), 3);
    const distances = new ThreeReplay.InstancedBufferAttribute(new Float32Array(count * 2), 2);
    let distance = 0;
    for (let i = 0; i < count; i++) {
      const [x, z] = states[i], [nextX, nextZ] = states[i + 1];
      starts.setXYZ(i, x, 0, z);
      ends.setXYZ(i, nextX, 0, nextZ);
      const length = Math.hypot(nextX - x, nextZ - z);
      distances.setXY(i, distance, distance + length);
      distance += length;
    }
    geometry.setAttribute("segmentStart", starts);
    geometry.setAttribute("segmentEnd", ends);
    geometry.setAttribute("segmentDistance", distances);
    geometry.instanceCount = count;

    super(geometry, new ThreeReplay.ShaderMaterial({
      depthWrite: false,
      alphaToCoverage: true,
      side: ThreeReplay.DoubleSide,
      uniforms: {
        tint: {value: new ThreeReplay.Color(color)},
        resolution: {value: new ThreeReplay.Vector2(1, 1)},
        radius: {value: width / 2},
        dash: {value: dash},
        gap: {value: gap},
      },
      vertexShader: `
        attribute vec3 segmentStart;
        attribute vec3 segmentEnd;
        attribute vec2 segmentDistance;
        uniform vec2 resolution;
        uniform float radius;
        uniform float dash;
        varying vec2 localPosition;
        varying float segmentLength;
        varying float pathDistance;

        void main() {
          vec4 start = projectionMatrix * modelViewMatrix * vec4(segmentStart, 1.0);
          vec4 end = projectionMatrix * modelViewMatrix * vec4(segmentEnd, 1.0);
          vec2 distances = segmentDistance;
          // Clip at the near plane before dividing by w.
          float startDepth = start.z + start.w;
          float endDepth = end.z + end.w;
          if (max(startDepth, endDepth) < 0.0) {
            gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
            return;
          }
          if (startDepth < 0.0) {
            float fraction = startDepth / (startDepth - endDepth);
            start = mix(start, end, fraction);
            distances.x = mix(distances.x, distances.y, fraction);
          } else if (endDepth < 0.0) {
            float fraction = endDepth / (endDepth - startDepth);
            end = mix(end, start, fraction);
            distances.y = mix(distances.y, distances.x, fraction);
          }

          vec2 delta = (end.xy / end.w - start.xy / start.w) * resolution * 0.5;
          segmentLength = length(delta);
          vec2 direction = segmentLength > 0.001 ? delta / segmentLength : vec2(1.0, 0.0);
          vec2 normal = vec2(-direction.y, direction.x);
          float extent = radius + 1.0;
          // A short overlap closes dashed segment joins without filling the gaps.
          float cap = dash > 0.0 ? 0.5 : extent;
          float along = mix(-cap, cap, position.x);
          float across = extent * position.y;
          vec4 clip = mix(start, end, position.x);
          clip.xy += (along * direction + across * normal) * 2.0 / resolution * clip.w;
          gl_Position = clip;
          // Cancel perspective interpolation for distances measured in screen pixels.
          localPosition = vec2(position.x * segmentLength + along, across) * clip.w;
          pathDistance = mix(distances.x, distances.y, position.x);
        }
      `,
      fragmentShader: `
        uniform vec3 tint;
        uniform float radius;
        uniform float dash;
        uniform float gap;
        varying vec2 localPosition;
        varying float segmentLength;
        varying float pathDistance;

        void main() {
          if (dash > 0.0 && mod(pathDistance, dash + gap) >= dash) discard;
          vec2 point = localPosition * gl_FragCoord.w;
          float distance = length(vec2(point.x - clamp(point.x, 0.0, segmentLength), point.y));
          float coverage = 1.0 - smoothstep(radius - 0.5, radius + 0.5, distance);
          if (coverage <= 0.0) discard;
          gl_FragColor = vec4(tint, coverage);
          #include <colorspace_fragment>
        }
      `,
    }));
    this.frustumCulled = false;
  }

  setResolution(width, height) {
    this.material.uniforms.resolution.value.set(width, height);
  }

  setTip(sampleX, sampleZ, x, z) {
    const {segmentStart, segmentEnd} = this.geometry.attributes;
    segmentStart.setXYZ(0, sampleX, 0, sampleZ);
    segmentEnd.setXYZ(0, x, 0, z);
    segmentStart.needsUpdate = segmentEnd.needsUpdate = true;
    this.geometry.instanceCount = sampleX === x && sampleZ === z ? 0 : 1;
  }
}
