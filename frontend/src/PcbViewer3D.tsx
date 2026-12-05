import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

export interface PcbPlacement {
  x_mm: number;
  y_mm: number;
  rot_deg: number;
  side: 'top' | 'bottom';
}

export interface PcbDesignData {
  f_sw_khz: number;
  board_w_mm: number;
  board_h_mm: number;
  inductor_uh: number;
  c_in_uf: number;
  c_out_uf: number;
  c_out_type: 'electrolytic' | 'mlcc';
  trace_width_mm: number;
  snubber_enabled: boolean;
  mosfet_rds_mohm: number;
  placements: Record<string, PcbPlacement>;
}

export interface DcBoardData {
  source: string;
  board_w_mm: number;
  board_h_mm: number;
  footprints: Array<{ ref: string }>;
}

interface PcbViewer3DProps {
  glbUrl?: string;
  dcBoard?: DcBoardData | null;
  passed: boolean;
  lossW: number;
  iteration: number;
  traceCount: number;
}

export const PcbViewer3D: React.FC<PcbViewer3DProps> = ({
  glbUrl = '/snapshots/atx48_s4.glb',
  dcBoard,
  passed,
  lossW,
  iteration,
  traceCount,
}) => {
  const mountRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cacheRef = useRef<Map<string, THREE.Object3D>>(new Map());
  const activeUrlRef = useRef<string>('');
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(
      34,
      container.clientWidth / Math.max(container.clientHeight, 1),
      0.05,
      50
    );
    // Framed comfortably back so the full PCB never clips at top or bottom
    camera.position.set(2.55, 2.45, 2.75);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.95;
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const pmrem = new THREE.PMREMGenerator(renderer);
    const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTex;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 0.02, 0);
    controls.minDistance = 1.4;
    controls.maxDistance = 7.0;

    // Balanced studio lighting with crisp contrast
    scene.add(new THREE.AmbientLight('#ffffff', 0.42));
    scene.add(new THREE.HemisphereLight('#ffffff', '#94a3b8', 0.65));
    const key = new THREE.DirectionalLight('#ffffff', 1.15);
    key.position.set(2.8, 5.5, 3.0);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    const d = 2.6;
    key.shadow.camera.left = -d;
    key.shadow.camera.right = d;
    key.shadow.camera.top = d;
    key.shadow.camera.bottom = -d;
    scene.add(key);

    const rim = new THREE.DirectionalLight('#ffffff', 0.45);
    rim.position.set(-3.0, 3.2, -2.6);
    scene.add(rim);

    const shadowPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(8, 8),
      new THREE.ShadowMaterial({ opacity: 0.14 })
    );
    shadowPlane.rotation.x = -Math.PI / 2;
    shadowPlane.position.y = -0.32;
    shadowPlane.receiveShadow = true;
    scene.add(shadowPlane);

    // Preload all 5 progressive KiCad GLBs for zero-flicker instant scrubbing
    const loader = new GLTFLoader();
    const urls = [0, 1, 2, 3, 4].map((s) => `/snapshots/atx48_s${s}.glb`);
    urls.forEach((url) => {
      loader.load(url, (gltf) => {
        const root = gltf.scene;
        const box = new THREE.Box3().setFromObject(root);
        const size = new THREE.Vector3();
        const center = new THREE.Vector3();
        box.getSize(size);
        box.getCenter(center);
        const maxDim = Math.max(size.x, size.y, size.z, 0.001);
        const s = 2.45 / maxDim;
        root.scale.setScalar(s);
        root.position.sub(center.multiplyScalar(s));
      root.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const m = obj as THREE.Mesh;
          m.castShadow = true;
          m.receiveShadow = true;
          const mat = m.material as THREE.MeshStandardMaterial;
          if (mat && mat.isMeshStandardMaterial) {
            const name = `${m.name} ${m.parent?.name ?? ''} ${mat.name}`.toLowerCase();
            if (name.includes('silkscreen')) {
              mat.color.set('#ffffff');
              mat.roughness = 0.65;
              mat.metalness = 0.0;
            } else if (name.includes('soldermask') || name.includes('_pcb')) {
              // Deep opaque dark emerald-charcoal so the board pops unmistakably on the light canvas
              mat.color.set('#072213');
              mat.roughness = 0.55;
              mat.metalness = 0.08;
              mat.opacity = 1;
              mat.transparent = false;
            } else if (name.includes('copper')) {
              mat.color.set('#e07b1a');
              mat.roughness = 0.25;
              mat.metalness = 0.85;
            } else if (name.includes('via')) {
              mat.color.set('#f5c542');
              mat.roughness = 0.2;
              mat.metalness = 0.92;
            }
          }
        }
      });
        root.visible = url === activeUrlRef.current;
        cacheRef.current.set(url, root);
        scene.add(root);
        if (url === activeUrlRef.current) setLoaded(true);
      });
    });

    let raf = 0;
    const animate = () => {
      raf = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    raf = requestAnimationFrame(animate);

    const ro = new ResizeObserver(() => {
      if (!container) return;
      camera.aspect = container.clientWidth / Math.max(container.clientHeight, 1);
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
    });
    ro.observe(container);

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      controls.dispose();
      envTex.dispose();
      pmrem.dispose();
      renderer.dispose();
    };
  }, []);

  // Swap visible preloaded KiCad GLB instantaneously on iteration change
  useEffect(() => {
    activeUrlRef.current = glbUrl;
    const heat = !passed && lossW > 0.9 ? Math.min(0.22, (lossW - 0.8) * 0.2) : 0;
    let found = false;
    for (const [url, root] of cacheRef.current.entries()) {
      const show = url === glbUrl;
      root.visible = show;
      if (show) {
        found = true;
        root.traverse((obj) => {
          if ((obj as THREE.Mesh).isMesh) {
            const mat = (obj as THREE.Mesh).material as THREE.MeshStandardMaterial;
            if (mat && mat.isMeshStandardMaterial) {
              if (heat > 0) {
                mat.emissive.set('#ff6a2b');
                mat.emissiveIntensity = heat;
              } else {
                mat.emissive.set('#000000');
                mat.emissiveIntensity = 0;
              }
            }
          }
        });
      }
    }
    if (found) setLoaded(true);
  }, [glbUrl, passed, lossW, iteration]);

  return (
    <div className="relative w-full h-full flex-1 min-h-[480px] flex flex-col">
      <div className="absolute top-2 left-2 z-10 pointer-events-none font-mono-tech text-[11px] text-muted bg-canvas/80 px-2 py-0.5 rounded-[2px]">
        {loaded
          ? `KiCad 10.0.8 · Iter ${iteration}/240 · ${traceCount} traces · ${dcBoard?.footprints.length ?? 115} parts`
          : 'Loading KiCad 3D stages…'}
      </div>
      <div ref={mountRef} className="flex-1 w-full h-full cursor-grab active:cursor-grabbing" />
    </div>
  );
};
