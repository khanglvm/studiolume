// Vanilla Three.js PMREM loader helper for StudioLume Radiance .hdr lighting domes.
// Compatible with Three.js r160+ (RGBELoader + PMREMGenerator).

import * as THREE from 'three';
import { RGBELoader } from 'three/examples/jsm/loaders/RGBELoader.js';

export async function applyStudioLumeHDRI(renderer, scene, hdrUrl, options = {}) {
  const { intensity = 1.0, asBackground = false, exposure = 1.0 } = options;

  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = exposure;

  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();

  const loader = new RGBELoader();
  const texture = await loader.loadAsync(hdrUrl);
  const envMap = pmrem.fromEquirectangular(texture).texture;

  scene.environment = envMap;
  if ('environmentIntensity' in scene) {
    scene.environmentIntensity = intensity;
  }
  if (asBackground) {
    scene.background = envMap;
  }

  texture.dispose();
  pmrem.dispose();
  return envMap;
}
