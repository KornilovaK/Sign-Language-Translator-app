import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {restoreWorld} from '../demo/world_recovery.mjs';
const examples = JSON.parse(readFileSync(new URL('../data/slovo-full-study/contact-study/world-recovery/examples.json',import.meta.url)));
for (const {length,anchors,expected} of examples) {
  const result = restoreWorld(anchors[1],anchors[2],length,true,1000);
  if (length>3) {assert.equal(result,null); continue;}
  const ref = expected.flat();
  assert.equal(result.points.length,ref.length);
  assert.ok(result.points.every((x,i)=>Math.abs(x-ref[i])<1e-7));
}
const left = new Float32Array(63), right = new Float32Array(63).fill(.001);
assert.equal(restoreWorld(left,right,1,false),null);
assert.equal(restoreWorld(left,right,1,true,1),null);
assert.equal(restoreWorld(left,right,0,true),null);
assert.equal(restoreWorld(left,right,4,true),null);
const us=[];
let checksum=0;
for (let batch=0;batch<110;batch++) {
  const t=performance.now();
  for (let i=0;i<1000;i++) checksum+=restoreWorld(left,right,3,true).points[i%189];
  if (batch>=10) us.push(performance.now()-t);
}
us.sort((a,b)=>a-b);
console.log('3-frame gap, batch-average microseconds per call (Node only)',us[49],us[94],checksum);
