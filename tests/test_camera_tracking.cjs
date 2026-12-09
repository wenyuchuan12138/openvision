const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const path=require('node:path');
vm.runInThisContext(fs.readFileSync(path.join(__dirname,'../src/camera_tracking.js'),'utf8'));
let seed=9;
const noise=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed>>>24;};
const texture=Uint8Array.from({length:40*40},noise);
function frame(x,y,visible=true) {
    const gray=new Uint8Array(120*90).fill(30);
    if(visible) for(let j=0;j<40;j++) for(let i=0;i<40;i++) gray[(y+j)*120+x+i]=texture[j*40+i];
    return {width:120,height:90,gray};
}
let previous=frame(20,20),box=[20,20,60,60];
for(let step=1;step<=8;step++) {
    const current=frame(20+step*3,20+step);
    box=OpenVisionFlow.advance(previous,current,box);
    assert.ok(box,`lost translation at ${step}`);
    assert.ok(Math.abs(box[0]-(20+step*3))<1);
    assert.ok(Math.abs(box[1]-(20+step))<1);
    previous=current;
}
assert.equal(OpenVisionFlow.advance(previous,frame(0,0,false),box),null,'removed target must lose its box');
assert.equal(OpenVisionFlow.advance(frame(0,0,false),frame(0,0,false),[30,30,60,60]),null,'no invented match on blank image');
assert.equal(OpenVisionFlow.advance(frame(20,20),frame(70,40),[20,20,60,60]),null,'large jump must require fresh detection');
console.log('PASS: motion sequence, disappearance, blank image, excessive displacement');
const tracker=new OpenVisionCameraTrack();
tracker.start('cups');
for(let n=0;n<6;n++) tracker.step({...frame(20+n*3,20+n),seq:n,t:n*67});
const detection={epoch:'cups',seq:0,width:120,height:90,boxes:[{bbox:[20,20,60,60],label:'cup',score:.8}]};
const lateTracker=new OpenVisionCameraTrack(15000,1500,{persistStationary:true});
lateTracker.start('cups');
const captured={...frame(20,20),seq:0,t:0};
lateTracker.step(captured);
lateTracker.rememberCapture(captured);
lateTracker.step({...frame(55,20),seq:1,t:19000});
assert.equal(lateTracker.accept(detection,19000),false,'late result cannot mark a moved target');
lateTracker.step({...frame(20,20),seq:2,t:20000});
assert.equal(lateTracker.accept(detection,20000),true,'late result can mark a visually unchanged target');
assert.equal(lateTracker.tracks.length,1);
const bounded=new OpenVisionCameraTrack(15000,1500,{persistStationary:true,captureBufferLimit:21600});
bounded.start('budget');
for(let i=0;i<4;i++) bounded.rememberCapture({...frame(20,20),seq:i,t:i});
assert.deepEqual([...bounded.captureAnchors.keys()],[2,3]);
assert.equal(bounded.captureBufferBytes,21600);
bounded.stop();
assert.equal(bounded.captureBufferBytes,0);
assert.equal(tracker.accept(detection,335),true);
assert.ok(Math.abs(tracker.tracks[0].bbox[0]-35)<1,'delayed box replays motion to latest frame');
tracker.start('pen');
assert.equal(tracker.tracks.length,0);
assert.equal(tracker.accept(detection,340),false,'old target response rejected');
tracker.step({...frame(20,20),seq:8,t:400});
const pen={...detection,epoch:'pen',seq:8};
assert.equal(tracker.accept(pen,400),true);
tracker.step({...frame(20,20),seq:9,t:2300});
assert.equal(tracker.tracks.length,0,'long camera observation gap clears unverified motion');
tracker.stop();
assert.equal(tracker.accept({...pen,seq:9},2300),false,'late response cannot resume stopped tracker');
console.log('PASS: delayed result replay, retarget, TTL and stop');

// A pen may be only five pixels wide at the tracking resolution. It must not
// be discarded solely for being narrower than a cup or a person.
const penTexture=Uint8Array.from({length:5*50},noise);
function penFrame(x,visible=true) {
    const gray=new Uint8Array(120*90).fill(30);
    if(visible) for(let y=0;y<50;y++) for(let i=0;i<5;i++) gray[(20+y)*120+x+i]=penTexture[y*5+i];
    return {width:120,height:90,gray};
}
let penBox=[30,20,35,70],penPrevious=penFrame(30);
for(let n=1;n<=6;n++) {
    const next=penFrame(30+n*2);
    penBox=OpenVisionFlow.advance(penPrevious,next,penBox);
    assert.ok(penBox,'narrow target must retain its measured motion');
    assert.ok(Math.abs(penBox[0]-(30+n*2))<1);
    penPrevious=next;
}
assert.equal(OpenVisionFlow.advance(penPrevious,penFrame(0,false),penBox),null);
console.log('PASS: narrow target motion and disappearance');

const partial=new OpenVisionCameraTrack(1000);
partial.start('occlusion');
partial.step({...frame(20,20),seq:0,t:0});
partial.accept({...detection,epoch:'occlusion',seq:0},0);
const covered=frame(22,20);
for(let y=20;y<60;y++) for(let x=22;x<30;x++) covered.gray[y*120+x]=30;
partial.step({...covered,seq:1,t:67});
assert.equal(partial.tracks.length,1,'visible features survive partial occlusion');
partial.accept({...detection,epoch:'occlusion',seq:1,boxes:[]},70);
assert.equal(partial.tracks.length,1,'one missed detection may retain measured motion');
assert.equal(partial.tracks[0].misses,1);
assert.equal(partial.tracks[0].detected,0,'a miss must not renew semantic evidence');
partial.step({...covered,seq:2,t:134});
partial.accept({...detection,epoch:'occlusion',seq:2,boxes:[]},140);
assert.equal(partial.tracks.length,0,'repeated misses must clear even on a stationary background');
partial.start('occlusion');
partial.step({...frame(20,20),seq:3,t:200});
partial.accept({...detection,epoch:'occlusion',seq:3},200);
partial.step({...frame(0,0,false),seq:4,t:267});
partial.accept({...detection,epoch:'occlusion',seq:4,boxes:[]},270);
assert.equal(partial.tracks.length,0,'complete disappearance must not be retained');
console.log('PASS: partial occlusion, bounded missed detection, complete disappearance');

const hdTexture=Uint8Array.from({length:6*50},noise);
function hdFrame(x,visible=true) {
    const gray=new Uint8Array(320*180).fill(30);
    if(visible) for(let y=0;y<50;y++) for(let i=0;i<6;i++) gray[(50+y)*320+x+i]=hdTexture[y*6+i];
    return {width:320,height:180,gray};
}
let hdPrevious=hdFrame(40),hdBox=[40,50,46,100];
for(let n=1;n<=8;n++) {
    const next=hdFrame(40+n*10);
    hdBox=OpenVisionFlow.advance(hdPrevious,next,hdBox);
    assert.ok(hdBox,'higher-resolution narrow target retains fast measured motion');
    assert.ok(Math.abs(hdBox[0]-(40+n*10))<1);
    hdPrevious=next;
}
assert.equal(OpenVisionFlow.advance(hdPrevious,hdFrame(0,false),hdBox),null);
console.log('PASS: HD narrow target motion and disappearance');

// Odd translations must remain valid after pyramid downsampling.
const hdNoise={width:320,height:180,gray:Uint8Array.from({length:320*180},noise)};
for(const [dx,dy] of [[1,1],[3,-3],[-5,7],[9,5],[-11,-9],[24,8],[-24,-8],[30,12]]) {
    const moved={width:320,height:180,gray:new Uint8Array(320*180)};
    for(let y=0;y<180;y++) for(let x=0;x<320;x++) {
        if(x-dx>=0 && x-dx<320 && y-dy>=0 && y-dy<180)
            moved.gray[y*320+x]=hdNoise.gray[(y-dy)*320+x-dx];
    }
    const shifted=OpenVisionFlow.advance(hdNoise,moved,[70,60,120,110]);
    assert.ok(shifted,`HD odd translation ${dx},${dy}`);
    assert.ok(Math.abs(shifted[0]-70-dx)<1 && Math.abs(shifted[1]-60-dy)<1);
}
console.log('PASS: HD pyramid odd translations');

const stationary=new OpenVisionCameraTrack();
stationary.start('static');
for(let n=0;n<12;n++) stationary.step({...frame(20,20),seq:n,t:n*67});
const originalAdvance=OpenVisionFlow.advance;
let replayCalls=0;
OpenVisionFlow.advance=(...args)=>{replayCalls++;return originalAdvance(...args);};
stationary.accept({...detection,epoch:'static'},737);
OpenVisionFlow.advance=originalAdvance;
assert.equal(stationary.tracks.length,1);
assert.equal(replayCalls,1,'stationary object is visually aligned without replaying every historical frame');
console.log('PASS: direct visual alignment avoids redundant replay');

// Reproduce the reported 3107 ms cloud latency while an object moves. Camera
// observation continues locally; cloud latency must not be a track lifetime.
const delayed=new OpenVisionCameraTrack();
delayed.start('network');
const moving=(n)=>({...frame(20+Math.round(12*Math.sin(n/14)),20),seq:n,t:n*67});
for(let n=0;n<=47;n++) delayed.step(moving(n));
assert.equal(delayed.accept({...detection,epoch:'network'},3149),true);
assert.equal(delayed.tracks.length,1,'a result older than 3 seconds still aligns');
for(let n=48;n<=360;n++) {
    delayed.step(moving(n));
    assert.equal(delayed.tracks.length,1,`continuous visual tracking lost at ${n}`);
    assert.ok(Math.abs(delayed.tracks[0].bbox[0]-(20+Math.round(12*Math.sin(n/14))))<1);
}
delayed.step({...frame(0,0,false),seq:361,t:361*67});
assert.equal(delayed.tracks.length,0,'long-lived track disappears with its object');
assert.equal(delayed.accept({...detection,epoch:'network'},361*67),false,'evicted history cannot revive an old object');
const vanished=new OpenVisionCameraTrack();
vanished.start('vanished');
for(let n=0;n<=47;n++) vanished.step({...frame(20,20,n<20),seq:n,t:n*67});
vanished.accept({...detection,epoch:'vanished'},3149);
assert.equal(vanished.tracks.length,0,'delayed detection does not resurrect a departed object');
console.log('PASS: cloud latency over 3 seconds, 24-second motion, departure and stale response');

for(const latency of [10050,14941]) {
    const slow=new OpenVisionCameraTrack();slow.start('slow');
    const count=Math.floor(latency/67);
    for(let n=0;n<=count;n++) slow.step(moving(n));
    assert.equal(slow.accept({...detection,epoch:'slow'},latency),true);
    assert.equal(slow.tracks.length,1,`result within history window ${latency}`);
    assert.ok(Math.abs(slow.tracks[0].bbox[0]-(20+Math.round(12*Math.sin(count/14))))<1);
    slow.step({...frame(0,0,false),seq:count+1,t:(count+1)*67});
    assert.equal(slow.tracks.length,0);
}
console.log('PASS: 10-second and near-limit delayed moving detections');

const labels=new OpenVisionCameraTrack();labels.start('labels');
const labelPacket=(seq,label)=>({...detection,epoch:'labels',seq,
    boxes:[{bbox:[20,20,60,60],label,score:.8}]});
for(let n=0;n<4;n++) {
    labels.step({...frame(20,20),seq:n,t:n*67});
    labels.accept(labelPacket(n,n===0||n===2?'cup':'bottle'),n*67);
    assert.equal(labels.tracks.length,1,'conflicting labels cannot create duplicate tracks');
    assert.equal(labels.tracks[0].label,'cup','isolated conflicting detection cannot rename track');
}
labels.step({...frame(20,20),seq:4,t:268});
labels.accept(labelPacket(4,'bottle'),268);
assert.equal(labels.tracks[0].label,'bottle','repeated evidence can correct an earlier label');
console.log('PASS: label stability, no duplicate conflict and repeated correction');

const recovery=new OpenVisionCameraTrack(15000,400);recovery.start('recovery');
recovery.step({...frame(20,20),seq:0,t:0});
recovery.accept({...detection,epoch:'recovery'},0);
recovery.step({...frame(23,20),seq:1,t:67});
recovery.step({...frame(0,0,false),seq:2,t:134});
assert.equal(recovery.tracks.length,0,'unverified position is hidden during blur');
assert.equal(recovery.recovering.length,1);
recovery.step({...frame(26,20),seq:3,t:268});
assert.equal(recovery.tracks.length,1,'clear image restores tracking without cloud response');
assert.ok(Math.abs(recovery.tracks[0].bbox[0]-26)<1);
for(let n=4;n<=11;n++) recovery.step({...frame(0,0,false),seq:n,t:n*67});
assert.equal(recovery.recovering.length,0,'departed object expires from recovery');
recovery.step({...frame(26,20),seq:12,t:804});
assert.equal(recovery.tracks.length,0,'expired recovery cannot resurrect a returning object');
recovery.stop();assert.equal(recovery.recovering.length,0);
console.log('PASS: transient visual loss recovery without detection, expiry and stop');

const confirmation=new OpenVisionCameraTrack();confirmation.start('confirmation');
confirmation.step({...frame(20,20),seq:0,t:0});
const initial={...detection,epoch:'confirmation'};
confirmation.accept(initial,0);
assert.equal(confirmation.tracks[0].confirmations,1,'first observation is tentative');
assert.equal(confirmation.accept(initial,1),false);
assert.equal(confirmation.tracks[0].confirmations,1,'duplicate response cannot confirm a class');
confirmation.step({...frame(22,20),seq:1,t:67});
confirmation.accept({...initial,seq:1,boxes:[{bbox:[22,20,62,60],label:'cup',score:.8}]},67);
assert.equal(confirmation.tracks[0].confirmations,2,'fresh agreeing observation confirms class');
confirmation.start('new-target');
assert.equal(confirmation.tracks.length,0,'retarget cannot inherit confirmation');
console.log('PASS: tentative class, independent confirmation and retarget reset');

const occluded=new OpenVisionCameraTrack();occluded.start('long-occlusion');
occluded.step({...frame(20,20),seq:0,t:0});
occluded.accept({...detection,epoch:'long-occlusion'},0);
for(let n=1;n<=12;n++) occluded.step({...frame(0,0,false),seq:n,t:n*67});
assert.equal(occluded.tracks.length,0,'fully hidden position is not presented as observed');
occluded.step({...frame(24,20),seq:13,t:871});
assert.equal(occluded.tracks.length,1,'appearance can recover after 800 ms occlusion');
assert.equal(occluded.tracks[0].misses,1,'recovery awaits detector confirmation');
for(let n=14;n<=40;n++) occluded.step({...frame(0,0,false),seq:n,t:n*67});
assert.equal(occluded.recovering.length,0,'long absence expires recovery evidence');
console.log('PASS: longer occlusion recovery and finite absence');

const impostor=new OpenVisionCameraTrack();impostor.start('appearance');
impostor.step({...frame(20,20),seq:0,t:0});
impostor.accept({...detection,epoch:'appearance'},0);
impostor.step({...frame(0,0,false),seq:1,t:67});
const different=frame(24,20);
for(let y=20;y<60;y++)for(let x=24;x<64;x++)different.gray[y*120+x]=noise();
impostor.step({...different,seq:2,t:201});
assert.equal(impostor.tracks.length,0,'different texture at nearby position must not inherit class');
impostor.stop();assert.equal(impostor.recovering.length,0);
console.log('PASS: recovery rejects unrelated appearance and clears on stop');

// Far-range small 8x8 object (e.g. distant helmet on 320w frame = 24x24 on 960w hi frame)
const tinyHiTex=Uint8Array.from({length:24*24},noise);
function distantFrame(hx,hy,visible=true) {
    const hiGray=new Uint8Array(960*540).fill(35);
    if(visible) for(let y=0;y<24;y++) for(let x=0;x<24;x++) hiGray[(hy+y)*960+hx+x]=tinyHiTex[y*24+x];
    const loGray=new Uint8Array(320*180).fill(35);
    if(visible) for(let y=0;y<8;y++) for(let x=0;x<8;x++) loGray[(Math.floor(hy/3)+y)*320+Math.floor(hx/3)+x]=tinyHiTex[y*3*24+x*3];
    return {width:320,height:180,gray:loGray,hi:{width:960,height:540,gray:hiGray}};
}
let farPrev=distantFrame(300,180), farBox=[100,60,108,68];
for(let s=1;s<=6;s++) {
    const farNext=distantFrame(300+s*6,180+s*3);
    farBox=OpenVisionFlow.advance(farPrev,farNext,farBox);
    assert.ok(farBox,`small distant target lost at step ${s}`);
    assert.ok(Math.abs(farBox[0]-(100+s*2))<1.2);
    assert.ok(Math.abs(farBox[1]-(60+s))<1.2);
    farPrev=farNext;
}
assert.equal(OpenVisionFlow.advance(farPrev,distantFrame(0,0,false),farBox),null,'vanished distant target clears');
console.log('PASS: native hi-res local window tracking for 8x8 distant targets');

// 1:1 ROI zoom coordinate back-projection and construction state confirmation
const roiTracker=new OpenVisionCameraTrack();roiTracker.start('roi-ppe');
roiTracker.step({...distantFrame(360,210),seq:1,t:100});
assert.equal(roiTracker.accept({
    epoch:'roi-ppe',seq:1,width:480,height:324,roi:[0.25,0.20,0.75,0.80],
    boxes:[{bbox:[120,102,144,126],label:'人员#1 · 未戴安全帽',score:.88,state:'violation'}]
},120),true);
assert.equal(roiTracker.tracks.length,1);
assert.equal(roiTracker.tracks[0].state,'violation');
assert.equal(roiTracker.tracks[0].confirmations,2,'server-verified construction state displays immediately');
assert.ok(Math.abs(roiTracker.tracks[0].bbox[0]-120)<1 && Math.abs(roiTracker.tracks[0].bbox[1]-70)<1,
    'ROI crop coordinates project accurately onto full tracking frame');
console.log('PASS: 1:1 ROI zoom projection and construction compliance state');

// Smooth low-interior-texture object (e.g. smooth white electrical box / dark door handle on wall)
// and anti-flicker stationary appearance persistence across missed server polls
function smoothObjectFrame(ox, oy, visible=true, bg=45) {
    const gray=new Uint8Array(320*180).fill(bg);
    if(visible) {
        // Smooth flat interior (195) with subtle inner handle bar (140) -> almost zero interior Harris corners!
        for(let y=0;y<36;y++) for(let x=0;x<26;x++) gray[(oy+y)*320+(ox+x)]=195;
        for(let y=14;y<22;y++) for(let x=6;x<18;x++) gray[(oy+y)*320+(ox+x)]=140;
    }
    return {width:320, height:180, gray};
}
const persist=new OpenVisionCameraTrack(15000, 1500, {persistStationary:true});
persist.start('anti-flicker');
persist.step({...smoothObjectFrame(120, 70), seq:1, t:0});
assert.equal(persist.accept({
    epoch:'anti-flicker', seq:1, width:320, height:180,
    boxes:[{bbox:[120,70,146,106], label:'electric meter', score:.38}]
}, 50), true);
assert.equal(persist.tracks.length, 1);

// 10 consecutive frames with mild micro-motion + 8 consecutive empty server responses:
// box MUST NOT flicker or vanish while the object remains visually present without drastic scene change!
for(let step=1; step<=40; step++) {
    const shiftX = Math.round(2 * Math.sin(step / 5));
    persist.step({...smoothObjectFrame(120 + shiftX, 70), seq:1+step, t:step*67});
    if(step % 5 === 0) {
        persist.accept({epoch:'anti-flicker', seq:1+step, width:320, height:180, boxes:[]}, step*67+20);
    }
    assert.equal(persist.tracks.length, 1, `smooth stationary object flickered out at step ${step}`);
}
// When the object is actually removed / large motion occurs, the box disappears immediately!
persist.step({...smoothObjectFrame(0, 0, false), seq:50, t:3000});
assert.equal(persist.tracks.length, 0, 'departed object clears immediately without ghost box');
console.log('PASS: smooth low-texture object tracking and anti-flicker stationary persistence');


