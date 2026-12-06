# StudioLume

StudioLume is a collection of 24 GPU-synthesized 32-bit Radiance (`.hdr`) studio product-shot lighting domes built for Three.js, React Three Fiber, Blender, Cinema 4D, and Unreal Engine.

Inspect all 24 studio rigs live on mirror chrome, brushed titanium, and clearcoat obsidian in the interactive WebGL2 previewer: [https://khanglvm.github.io/studiolume/](https://khanglvm.github.io/studiolume/)

## Why studio domes instead of outdoor HDRIs

Public HDRI libraries focus on outdoor parks, streets, and rooms. When you load a street HDRI onto a dark-mode SaaS 3D hero object or metallic product render, green trees and irregular windows smear across reflections.

StudioLume synthesizes physically feathered 3D studio softboxes, parabolic reflectors, overhead LED louvers, and rim strips directly in linear 32-bit floating point (peak radiance `7.5x` to `16.0x`), exported as standard uncompressed Radiance RGBE (`.hdr`) files compatible with `THREE.RGBELoader`, `@react-three/drei`, Blender Cycles/EEVEE, and Unreal Engine.

## Free MIT starter pack (included in this repo)

Six 1K (`1024x512`) studio `.hdr` domes (one from each lighting family) live in `starter-hdr/` under the MIT license, along with the full PyTorch CUDA synthesis script (`render_studiolume.py`) and drop-in presets:

- `01-obsidian-rim-1k.hdr` (Dark SaaS)
- `05-titanium-watch-box-1k.hdr` (Luxury Chrome)
- `09-arctic-prism-dome-1k.hdr` (Frosted Glass)
- `13-showroom-overhead-grid-1k.hdr` (Automotive Cyclorama)
- `17-golden-hour-window-1k.hdr` (Warm Editorial)
- `21-cyan-magenta-split-1k.hdr` (Cyber Neon)

### React Three Fiber (`@react-three/drei`)

```jsx
import { StudioLumeEnvironment } from './presets/StudioLumeEnvironment';

<StudioLumeEnvironment file="/hdr/01-obsidian-rim-1k.hdr" intensity={1.05} />
```

### Vanilla Three.js (`RGBELoader` + `PMREMGenerator`)

```js
import { applyStudioLumeHDRI } from './presets/three-studiolume';

await applyStudioLumeHDRI(renderer, scene, '/hdr/01-obsidian-rim-1k.hdr', {
  intensity: 1.05,
  exposure: 1.0,
});
```

### Blender 4.x / 5.x

```bash
blender --background --python presets/blender_load_studiolume.py -- starter-hdr/01-obsidian-rim-1k.hdr
```

## StudioLume Pro Vault ($29 one-time)

Need all 24 calibrated lighting rigs across web, real-time, and cinema resolutions? The full commercial vault on [Whop](https://whop.com/khang-le/studiolume-pro-24-4k-studio-hdri-lighting-domes/) includes:

- All 24 studio lighting domes in three calibrated resolutions: `1K` (`1024x512` for web/Three.js), `2K` (`2048x1024` for Spline/WebGPU), and `4K` (`4096x2048` for Blender Cycles/Cinema 4D/Unreal) = **72 Radiance `.hdr` files**
- 24 GPU-raytraced 3-sphere material reference cards
- React Three Fiber, Three.js, and Blender World Shader integration presets
- Perpetual royalty-free commercial license (`LICENSE-COMMERCIAL.md`)

**Bundle and Save $28:** Get **StudioLume Pro + TerraKit Pro + FormaProps Pro** together in the [3D Creator Studio Bundle ($59 one-time on Whop)](https://whop.com/khang-le/3d-creator-studio-bundle-studiolume-terrakit-formaprops/).

Also available alongside our other developer kits on [Whop](https://whop.com/khang-le/): [TerraKit](https://khanglvm.github.io/terrakit/), [FormaProps](https://khanglvm.github.io/formaprops/), [SonicLaunch](https://github.com/khanglvm/soniclaunch), [ShaderLoop](https://github.com/khanglvm/shaderloop), and [ClipVault](https://github.com/khanglvm/clipvault).
