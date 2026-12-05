// Drop-in React Three Fiber component for StudioLume .hdr studio lighting domes.
// Usage: <StudioLumeEnvironment file="/hdr/01-obsidian-rim-1k.hdr" intensity={1.1} />

import React from 'react';
import { Environment } from '@react-three/drei';

export function StudioLumeEnvironment({
  file = '/hdr/01-obsidian-rim-1k.hdr',
  intensity = 1.0,
  background = false,
  backgroundBlurriness = 0.35,
  rotation = [0, 0, 0],
}) {
  return (
    <Environment
      files={file}
      background={background}
      backgroundBlurriness={backgroundBlurriness}
      environmentIntensity={intensity}
      environmentRotation={rotation}
    />
  );
}
