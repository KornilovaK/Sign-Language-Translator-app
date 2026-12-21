// One tracked hand. Each anchor contains 21 local xyz triples in metres.
// No handedness inference. The caller must verify track continuity.
export function restoreWorld(before, after, gap, sameTrack, maxMotionMm = 10) {
  if (sameTrack !== true || !Number.isInteger(gap) || gap < 1 || gap > 3 ||
      !Number.isFinite(maxMotionMm) || maxMotionMm < 0 ||
      before?.length !== 63 || after?.length !== 63) return null;
  let displacement = 0;
  for (let i = 0; i < 63; i += 3) {
    const dx = after[i] - before[i], dy = after[i+1] - before[i+1], dz = after[i+2] - before[i+2];
    displacement += Math.sqrt(dx*dx + dy*dy + dz*dz);
  }
  const meanMotionMm = displacement * 1000 / 21;
  if (!Number.isFinite(meanMotionMm) || meanMotionMm > maxMotionMm) return null;
  const points = new Float32Array(63 * gap);
  for (let t = 0; t < gap; t++) {
    const u = (t+1) / (gap+1);
    for (let j = 0; j < 63; j++) {
      if (!Number.isFinite(before[j]) || !Number.isFinite(after[j])) return null;
      points[63*t+j] = before[j]*(1-u) + after[j]*u;
    }
  }
  return {points, meanMotionMm, imputed: true};
}
