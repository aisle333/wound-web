// 3D 표면 뷰어 (.ply 점군 또는 메쉬). 마우스로 돌리기, 휠로 확대.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";

export class Viewer3D {
  constructor(box) {
    this.box = box;
    this.zScale = 2;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    box.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(40, 4 / 3, 0.1, 5000);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.7));
    const dl = new THREE.DirectionalLight(0xffffff, 0.8);
    dl.position.set(1, 1, 2);
    this.scene.add(dl);
    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.empty = document.createElement("div");
    this.empty.className = "empty";
    box.appendChild(this.empty);
    new ResizeObserver(() => this.resize()).observe(box);
    this.resize();
    const loop = () => { this.controls.update(); this.renderer.render(this.scene, this.camera); requestAnimationFrame(loop); };
    loop();
  }

  resize() {
    const w = this.box.clientWidth, h = this.box.clientHeight || w * 0.75;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  clear(msg) {
    this.group.clear();
    this.empty.textContent = msg || "";
    this.empty.style.display = msg ? "flex" : "none";
  }

  async load(url) {
    if (!url) return this.clear("3D 파일 없음");
    this.clear("불러오는 중…");
    const geo = await new PLYLoader().loadAsync(url);
    geo.computeBoundingBox();
    const c = new THREE.Vector3();
    geo.boundingBox.getCenter(c);
    geo.translate(-c.x, -c.y, -c.z);
    const hasColor = !!geo.getAttribute("color");
    let obj;
    if (geo.index) {
      geo.computeVertexNormals();
      obj = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: hasColor, color: hasColor ? 0xffffff : 0xd9a38f, side: THREE.DoubleSide }));
    } else {
      obj = new THREE.Points(geo, new THREE.PointsMaterial({ size: 0.6, vertexColors: hasColor, color: hasColor ? 0xffffff : 0xd9a38f }));
    }
    this.clear("");
    this.group.add(obj);
    this.group.scale.set(1, 1, this.zScale);
    const size = new THREE.Vector3();
    geo.boundingBox.getSize(size);
    const r = Math.max(size.x, size.y) || 50;
    this.camera.position.set(0, -r * 1.1, r * 0.9);
    this.camera.up.set(0, 0, 1);
    this.controls.target.set(0, 0, 0);
    this.controls.update();
  }

  setZScale(s) {
    this.zScale = s;
    this.group.scale.set(1, 1, s);
  }
}
