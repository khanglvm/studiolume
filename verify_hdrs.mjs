#!/usr/bin/env node
/**
 * Verifies Radiance 32-bit RGBE (.hdr) headers, byte lengths, and non-zero HDR energy
 * across all starter .hdr files and manifest entries.
 */

import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';

const ROOT = '/Volumes/Data/projects/personal/studiolume';
const manifest = JSON.parse(fs.readFileSync(path.join(ROOT, 'docs/manifest.json'), 'utf8'));
assert.equal(manifest.length, 24, 'Expected 24 studio rigs in manifest.json');

const starters = manifest.filter((r) => r.starter);
assert.equal(starters.length, 6, 'Expected 6 MIT starter rigs');

for (const rig of manifest) {
  assert.ok(fs.existsSync(path.join(ROOT, 'docs', rig.previewEnv)), `Missing env preview: ${rig.previewEnv}`);
  assert.ok(fs.existsSync(path.join(ROOT, 'docs', rig.previewCard)), `Missing card preview: ${rig.previewCard}`);
}

for (const rig of starters) {
  const fp = path.join(ROOT, rig.starterHdr);
  const buf = fs.readFileSync(fp);
  const head = buf.subarray(0, 220).toString('ascii');
  assert.ok(head.startsWith('#?RADIANCE\n'), `${rig.id}: missing #?RADIANCE magic`);
  assert.ok(head.includes('FORMAT=32-bit_rle_rgbe'), `${rig.id}: missing RGBE format`);
  const m = head.match(/-Y (\d+) \+X (\d+)\n/);
  assert.ok(m, `${rig.id}: missing resolution header`);
  const h = Number(m[1]), w = Number(m[2]);
  const dataStart = head.indexOf(m[0]) + m[0].length;
  assert.equal(buf.length - dataStart, h * w * 4, `${rig.id}: exact RGBE payload size`);
  // Verify peak exponent > 128 (true HDR > 1.0 linear radiance)
  let maxExp = 0;
  for (let i = dataStart + 3; i < buf.length; i += 4) {
    if (buf[i] > maxExp) maxExp = buf[i];
  }
  assert.ok(maxExp >= 131, `${rig.id}: expected true HDR exponent >= 131, got ${maxExp}`);
  console.log(`PASS ${rig.id}: ${w}x${h} Radiance RGBE, peak_exp=${maxExp} (~${(2 ** (maxExp - 128)).toFixed(1)}x)`);
}

console.log(`ALL ${manifest.length} RIGS & ${starters.length} STARTER .HDR FILES VERIFIED!`);
