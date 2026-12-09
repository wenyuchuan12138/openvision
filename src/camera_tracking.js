/* Sparse patch tracking + whole-box normalized appearance correlation + stationary
   anti-flicker persistence between server detections. No semantic classification. */
globalThis.OpenVisionFlow = (() => {
    const median = a => [...a].sort((x,y)=>x-y)[Math.floor(a.length/2)];
    function patch(frame, x, y, radius=3, minEnergy=35) {
        x=Math.round(x); y=Math.round(y);
        if(x<radius || y<radius || x>=frame.width-radius || y>=frame.height-radius) return null;
        const values=[];
        for(let dy=-radius;dy<=radius;dy++) for(let dx=-radius;dx<=radius;dx++)
            values.push(frame.gray[(y+dy)*frame.width+x+dx]);
        const mean=values.reduce((a,b)=>a+b,0)/values.length;
        const centered=values.map(v=>v-mean);
        const energy=Math.sqrt(centered.reduce((a,v)=>a+v*v,0));
        return energy<minEnergy ? null : {values:centered,energy};
    }
    function search(source, target, x, y, options={}) {
        const {radius=8,kernel=3,centerX=x,centerY=y,minimum=.82,margin=.04,minEnergy=35}=options;
        const template=patch(source,x,y,kernel,minEnergy);
        if(!template) return null;
        const candidates=[];
        let best=null;
        for(let dy=-radius;dy<=radius;dy++) for(let dx=-radius;dx<=radius;dx++) {
            const cx=Math.round(centerX)+dx,cy=Math.round(centerY)+dy;
            if(cx<kernel || cy<kernel || cx>=target.width-kernel || cy>=target.height-kernel) continue;
            let dot=0,sum=0,squares=0,i=0;
            for(let py=-kernel;py<=kernel;py++) for(let px=-kernel;px<=kernel;px++) {
                const value=target.gray[(cy+py)*target.width+cx+px];
                dot+=template.values[i++]*value;sum+=value;squares+=value*value;
            }
            const energy=Math.sqrt(Math.max(0,squares-sum*sum/template.values.length));
            if(energy>=minEnergy) {
                const candidate={x:cx,y:cy,score:dot/(template.energy*energy)};
                candidates.push(candidate);
                if(!best || candidate.score>best.score) best=candidate;
            }
        }
        if(!best || best.score<minimum) return null;
        let other=-Infinity;
        for(const c of candidates) if(Math.hypot(c.x-best.x,c.y-best.y)>2) other=Math.max(other,c.score);
        return best.score-other<margin ? null : best;
    }
    function half(frame) {
        if(frame.half) return frame.half;
        const width=Math.floor(frame.width/2),height=Math.floor(frame.height/2),gray=new Uint8Array(width*height);
        const weights=[1,4,6,4,1],horizontal=new Float32Array(width*frame.height);
        for(let y=0;y<frame.height;y++) for(let x=0;x<width;x++)
            for(let k=0;k<5;k++) horizontal[y*width+x]+=
                weights[k]*frame.gray[y*frame.width+Math.max(0,Math.min(frame.width-1,x*2+k-2))];
        for(let y=0;y<height;y++) for(let x=0;x<width;x++) {
            let value=0;
            for(let k=0;k<5;k++) value+=weights[k]*horizontal[Math.max(0,Math.min(frame.height-1,y*2+k-2))*width+x];
            gray[y*width+x]=value/256;
        }
        return frame.half={width,height,gray};
    }
    function match(source,target,x,y,kernel=3) {
        if(source.width<=240 || kernel<3) return search(source,target,x,y,{kernel,minEnergy:kernel<3?26:35});
        const coarse=search(half(source),half(target),x/2,y/2,{radius:6,kernel:2,minimum:.3,margin:.02});
        const fine=coarse && search(source,target,x,y,{radius:3,centerX:coarse.x*2,centerY:coarse.y*2});
        const local=fine || search(source,target,x,y,{radius:12});
        if(local) return local;
        const low=search(half(half(source)),half(half(target)),x/4,y/4,
            {radius:8,kernel:2,minimum:.3,margin:.02});
        if(!low) return null;
        const middle=search(half(source),half(target),x/2,y/2,
            {radius:3,kernel:2,centerX:low.x*2,centerY:low.y*2,minimum:.5,margin:.02});
        return middle && search(source,target,x,y,
            {radius:3,centerX:middle.x*2,centerY:middle.y*2});
    }
    function subFrame(frame, left, top, right, bottom) {
        const width=right-left, height=bottom-top, gray=new Uint8Array(width*height);
        for(let y=0;y<height;y++) {
            const srcOffset=(top+y)*frame.width+left;
            gray.set(frame.gray.subarray(srcOffset, srcOffset+width), y*width);
        }
        return {width, height, gray};
    }

    /* Zero-mean Normalized Cross-Correlation over a slightly padded box grid (including perimeter silhouette)
       so smooth real-world objects (electrical boxes, door handles, cups) stay locked without corner flicker. */
    function sampleBoxGrid(frame, box, cols=14, rows=14, padPx=2) {
        const x1=box[0]-padPx, y1=box[1]-padPx, x2=box[2]+padPx, y2=box[3]+padPx;
        const bw=x2-x1, bh=y2-y1;
        if(bw<4 || bh<4) return null;
        const vals=new Float32Array(cols*rows);
        let sum=0, idx=0;
        for(let r=0;r<rows;r++) {
            const py=Math.round(y1 + bh*(r+0.5)/rows);
            if(py<0 || py>=frame.height) return null;
            const rowOff=py*frame.width;
            for(let c=0;c<cols;c++) {
                const px=Math.round(x1 + bw*(c+0.5)/cols);
                if(px<0 || px>=frame.width) return null;
                const v=frame.gray[rowOff+px];
                vals[idx++]=v; sum+=v;
            }
        }
        const mean=sum/vals.length;
        let sq=0;
        for(let i=0;i<vals.length;i++) { vals[i]-=mean; sq+=vals[i]*vals[i]; }
        const energy=Math.sqrt(sq);
        return energy>=28 ? {vals, energy} : null;
    }
    function boxSimilarity(frameA, boxA, frameB, boxB) {
        if(!frameA || !frameB) return 0;
        const gA=sampleBoxGrid(frameA, boxA), gB=sampleBoxGrid(frameB, boxB);
        if(!gA || !gB) return 0;
        const ratio=gB.energy/gA.energy;
        if(ratio<0.42 || ratio>2.4) return 0;
        let dot=0;
        for(let i=0;i<gA.vals.length;i++) dot+=gA.vals[i]*gB.vals[i];
        return dot/(gA.energy*gB.energy);
    }
    function frameDifference(frameA, frameB) {
        if(!frameA || !frameB || frameA.gray.length!==frameB.gray.length) return 255;
        const step=Math.max(1, Math.floor(frameA.gray.length/1200));
        let sum=0, count=0;
        for(let i=0;i<frameA.gray.length;i+=step) {
            sum+=Math.abs(frameA.gray[i]-frameB.gray[i]);
            count++;
        }
        return count ? sum/count : 255;
    }
    function staticBoxMatches(a,b,box) {
        const left=Math.max(0,Math.floor(box[0])), top=Math.max(0,Math.floor(box[1]));
        const right=Math.min(a.width,Math.ceil(box[2])), bottom=Math.min(a.height,Math.ceil(box[3]));
        let difference=0, count=0;
        for(let y=top;y<bottom;y++) for(let x=left;x<right;x++) {
            const index=y*a.width+x;
            difference+=Math.abs(a.gray[index]-b.gray[index]);
            count++;
        }
        return count>0 && difference/count<=2;
    }
    function trackSmoothBox(previous, current, box) {
        const bw=box[2]-box[0], bh=box[3]-box[1];
        if(Math.min(bw,bh)<4 || Math.max(bw,bh)<8) return null;
        const tpl=sampleBoxGrid(previous, box);
        if(!tpl) return null;
        const radius=previous.width>240 ? 8 : 5;
        let best=null;
        for(let dy=-radius;dy<=radius;dy++) {
            for(let dx=-radius;dx<=radius;dx++) {
                const cand=[box[0]+dx, box[1]+dy, box[2]+dx, box[3]+dy];
                if(cand[0]<0 || cand[1]<0 || cand[2]>=current.width || cand[3]>=current.height) continue;
                const g=sampleBoxGrid(current, cand);
                if(!g) continue;
                const ratio=g.energy/tpl.energy;
                if(ratio<0.48 || ratio>2.1) continue;
                let dot=0;
                for(let i=0;i<tpl.vals.length;i++) dot+=tpl.vals[i]*g.vals[i];
                const score=dot/(tpl.energy*g.energy);
                // Slightly prefer (0,0) when scores tie within sensor noise so stationary boxes don't drift
                const adj=score - Math.hypot(dx,dy)*0.0015;
                if(!best || adj>best.adj) best={dx, dy, score, adj};
            }
        }
        if(!best || best.score<0.86) return null;
        return [
            Math.max(0, box[0]+best.dx),
            Math.max(0, box[1]+best.dy),
            Math.min(current.width, box[2]+best.dx),
            Math.min(current.height, box[3]+best.dy),
        ];
    }

    function advanceCore(previous,current,box) {
        if(previous.width!==current.width || previous.height!==current.height) return null;
        const [x1,y1,x2,y2]=box;
        const bw=x2-x1, bh=y2-y1, minSide=Math.min(bw,bh), maxSide=Math.max(bw,bh);
        const compactSmall = minSide>=5 && maxSide>=6 && maxSide<16;
        if(!compactSmall && (minSide<3 || maxSide<12)) return null;
        const kernel = compactSmall ? 2 : 3;
        const minSpacing = maxSide<16 ? 1.8 : 5;
        const cornerFloor = compactSmall ? 65 : 100;
        const points=[];
        // Include perimeter (0..9) as well as interior so smooth objects with boundary edges find features
        for(let gy=0;gy<=9;gy++) for(let gx=0;gx<=9;gx++) {
            const x=Math.round(x1+bw*gx/9), y=Math.round(y1+bh*gy/9);
            const p=patch(previous,x,y,kernel,compactSmall?26:35);
            if(p) {
                let xx=0,yy=0,xy=0;
                const gradR = compactSmall ? 1 : 2;
                if(x<gradR+1 || y<gradR+1 || x>=previous.width-gradR-1 || y>=previous.height-gradR-1) continue;
                for(let py=-gradR;py<=gradR;py++) for(let px=-gradR;px<=gradR;px++) {
                    const k=(y+py)*previous.width+x+px;
                    const dx=previous.gray[k+1]-previous.gray[k-1];
                    const dy=previous.gray[k+previous.width]-previous.gray[k-previous.width];
                    xx+=dx*dx;yy+=dy*dy;xy+=dx*dy;
                }
                const corner=(xx+yy-Math.sqrt((xx-yy)**2+4*xy*xy))/2;
                if(corner>cornerFloor) points.push({x,y,energy:corner});
            }
        }
        points.sort((a,b)=>b.energy-a.energy);
        const selected=[];
        for(const p of points) {
            if(selected.every(q=>Math.hypot(p.x-q.x,p.y-q.y)>minSpacing)) selected.push(p);
            if(selected.length===12) break;
        }
        if(selected.length>=3) {
            const flows=[];
            for(const p of selected) {
                const q=match(previous,current,p.x,p.y,kernel);
                if(!q) continue;
                const back=match(current,previous,q.x,q.y,kernel);
                if(back && Math.hypot(back.x-p.x,back.y-p.y)<=(compactSmall?1.2:1.5))
                    flows.push({x:p.x,y:p.y,dx:q.x-p.x,dy:q.y-p.y});
            }
            if(flows.length>=3 && flows.length>=selected.length*.5) {
                let dx=median(flows.map(p=>p.dx)),dy=median(flows.map(p=>p.dy));
                let inliers=flows.filter(p=>Math.hypot(p.dx-dx,p.dy-dy)<2.5);
                if(inliers.length<3 || inliers.length<flows.length*.6) {
                    let best=null;
                    for(let i=0;i<flows.length;i++) for(let j=i+1;j<flows.length;j++) {
                        const p=flows[i],q=flows[j],ux=q.x-p.x,uy=q.y-p.y,den=ux*ux+uy*uy;
                        if(den<100) continue;
                        const vx=ux+q.dx-p.dx,vy=uy+q.dy-p.dy;
                        const a=(ux*vx+uy*vy)/den,b=(ux*vy-uy*vx)/den;
                        if(Math.hypot(a,b)<.9 || Math.hypot(a,b)>1.1 || Math.abs(Math.atan2(b,a))>.35) continue;
                        const tx=p.x+p.dx-a*p.x+b*p.y,ty=p.y+p.dy-b*p.x-a*p.y;
                        const good=flows.filter(r=>Math.hypot(a*r.x-b*r.y+tx-r.x-r.dx,
                            b*r.x+a*r.y+ty-r.y-r.dy)<2);
                        if(!best || good.length>best.good.length) best={a,b,tx,ty,good};
                    }
                    if(best) {
                        inliers=best.good;
                        const cx=(x1+x2)/2,cy=(y1+y2)/2;
                        dx=best.a*cx-best.b*cy+best.tx-cx;
                        dy=best.b*cx+best.a*cy+best.ty-cy;
                    }
                }
                if(inliers.length>=3 && inliers.length>=flows.length*.6) {
                    const ratios=[];
                    for(let i=0;i<inliers.length;i++) for(let j=i+1;j<inliers.length;j++) {
                        const a=inliers[i],b=inliers[j],distance=Math.hypot(a.x-b.x,a.y-b.y);
                        if(distance>10) ratios.push(Math.hypot(a.x+a.dx-b.x-b.dx,a.y+a.dy-b.y-b.dy)/distance);
                    }
                    const scale=ratios.length ? Math.max(.9,Math.min(1.1,median(ratios))) : 1;
                    const cx=(x1+x2)/2+dx,cy=(y1+y2)/2+dy,w=bw*scale,h=bh*scale;
                    if(cx>=0 && cy>=0 && cx<current.width && cy<current.height) {
                        return [Math.max(0,cx-w/2),Math.max(0,cy-h/2),
                                Math.min(current.width,cx+w/2),Math.min(current.height,cy+h/2)];
                    }
                }
            }
        }
        // Fallback for smooth low-corner objects (white electrical cabinets, handles, cups, monitors):
        // track whole-box silhouette via zero-mean normalized cross-correlation when scene motion is local.
        return trackSmoothBox(previous, current, box);
    }
    function advance(previous,current,box) {
        if(previous.width!==current.width || previous.height!==current.height) return null;
        const bw=box[2]-box[0], bh=box[3]-box[1];
        if(previous.hi && current.hi && previous.hi.width===current.hi.width &&
           previous.hi.height===current.hi.height && Math.max(bw,bh)<28) {
            const sx=previous.hi.width/previous.width, sy=previous.hi.height/previous.height;
            const hb=[box[0]*sx, box[1]*sy, box[2]*sx, box[3]*sy];
            const pad=Math.max(36, Math.ceil(Math.max(hb[2]-hb[0], hb[3]-hb[1])*2.5));
            const left=Math.max(0, Math.floor(hb[0]-pad)), top=Math.max(0, Math.floor(hb[1]-pad));
            const right=Math.min(previous.hi.width, Math.ceil(hb[2]+pad));
            const bottom=Math.min(previous.hi.height, Math.ceil(hb[3]+pad));
            if(right-left>=24 && bottom-top>=24) {
                const moved=advanceCore(
                    subFrame(previous.hi,left,top,right,bottom),
                    subFrame(current.hi,left,top,right,bottom),
                    [hb[0]-left, hb[1]-top, hb[2]-left, hb[3]-top]
                );
                if(moved) return [
                    Math.max(0,(moved[0]+left)/sx), Math.max(0,(moved[1]+top)/sy),
                    Math.min(current.width,(moved[2]+left)/sx), Math.min(current.height,(moved[3]+top)/sy)
                ];
            }
        }
        return advanceCore(previous,current,box);
    }
    return {advance, boxSimilarity, frameDifference, staticBoxMatches};
})();

globalThis.OpenVisionCameraTrack = class {
    constructor(ttl=15000, recoveryMs=1500, options={}) {
        this.ttl=ttl;
        this.recoveryMs=recoveryMs;
        this.persistStationary=Boolean(options.persistStationary);
        this.stationaryMaxMisses=options.stationaryMaxMisses ?? 24;
        this.stationaryTtl=options.stationaryTtl ?? 60000;
        this.captureBufferLimit=options.captureBufferLimit ?? 32*1024*1024;
        this.smoothAlpha=options.smoothAlpha ?? 0.55;
        this.stop();
    }
    start(epoch) {
        this.epoch=epoch; this.active=true; this.frames=[]; this.tracks=[]; this.recovering=[];
        this.lastAccepted=-1;
        this.captureAnchors=new Map();
        this.captureBufferBytes=0;
    }
    stop() { this.start(''); this.active=false; }
    rememberCapture(frame) {
        if(this.persistStationary) {
            const {width,height,gray,t,seq}=frame;
            if(this.captureAnchors.has(seq)) return;
            this.captureAnchors.set(seq,{width,height,gray,t,seq});
            this.captureBufferBytes+=gray.byteLength;
            for(const [key,anchor] of this.captureAnchors) {
                if(t-anchor.t<=this.stationaryTtl && this.captureAnchors.size<=640 &&
                   this.captureBufferBytes<=this.captureBufferLimit) break;
                this.captureBufferBytes-=anchor.gray.byteLength;
                this.captureAnchors.delete(key);
            }
        }
    }
    _isStationaryPresent(track, latest) {
        if(!this.persistStationary || !latest || !track.anchorFrame || !track.anchorBox) return false;
        if(latest.t - track.detected > this.stationaryTtl) return false;
        if((track.misses||0) >= this.stationaryMaxMisses) return false;
        // Reject persistence if global camera scene changed drastically (large pan/motion)
        const sceneDiff=OpenVisionFlow.frameDifference(track.anchorFrame, latest);
        if(sceneDiff > 28) return false;
        // Reject persistence if object displaced significantly from its last confirmed position
        const [ax1,ay1,ax2,ay2]=track.anchorBox, [bx1,by1,bx2,by2]=track.bbox;
        const aw=Math.max(6, ax2-ax1), ah=Math.max(6, ay2-ay1);
        const shift=Math.hypot((bx1+bx2)*0.5-(ax1+ax2)*0.5, (by1+by2)*0.5-(ay1+ay2)*0.5);
        if(shift > Math.max(aw, ah)*1.25 || shift > latest.width*0.20) return false;
        // Verify visual appearance of the object is genuinely still there at track.bbox
        const sim=OpenVisionFlow.boxSimilarity(track.anchorFrame, track.anchorBox, latest, track.bbox);
        return sim >= 0.78;
    }
    step(frame) {
        const previous=this.frames.at(-1);
        if(previous && frame.seq<=previous.seq) return;
        if(previous && this.active) {
            const pending=this.recovering;this.recovering=[];
            this.tracks=this.tracks.flatMap(track=>{
                if(frame.t-previous.t>500) return [];
                const bbox=OpenVisionFlow.advance(previous,frame,track.bbox);
                if(bbox) return [{...track,bbox}];
                // If scene barely changed and object's visual template still matches in place, hold steady!
                if(this._isStationaryPresent(track, frame)) {
                    return [track];
                }
                pending.push({track,anchor:previous});return [];
            });
            for(const item of pending) {
                if(frame.t-item.anchor.t>this.recoveryMs) continue;
                if(item.lastAttempt && frame.t-item.lastAttempt<120) {
                    this.recovering.push(item);continue;
                }
                const bbox=OpenVisionFlow.advance(item.anchor,frame,item.track.bbox);
                if(bbox) this.tracks.push({...item.track,bbox,misses:Math.max(1, item.track.misses||1)});
                else this.recovering.push({...item,lastAttempt:frame.t});
            }
        }
        this.frames.push(frame);
        this.frames=this.frames.filter(f=>frame.t-f.t<this.ttl+400).slice(-256);
        for(let i=0;i<this.frames.length-48;i++) if(this.frames[i].hi) delete this.frames[i].hi;
    }
    accept(packet,now) {
        if(!this.active || packet.epoch!==this.epoch || packet.seq<=this.lastAccepted) return false;
        const index=this.frames.findIndex(f=>f.seq===packet.seq);
        const first=this.frames[index] || this.captureAnchors.get(packet.seq);
        if(!first) return false;
        const latest=this.frames.at(-1);
        const late=index<0 || now-first.t>this.ttl;
        if(late && (!this.persistStationary || !latest || now-first.t>this.stationaryTtl ||
            now-latest.t>500 || first.width!==latest.width || first.height!==latest.height ||
            OpenVisionFlow.frameDifference(first,latest)>2)) return false;
        // Compact reference copy without .hi pyramid so anchorFrame never leaks large buffers
        const anchorRef={width:first.width, height:first.height, gray:first.gray, t:first.t, seq:first.seq};
        if(!(packet.width>0 && packet.height>0) || !Array.isArray(packet.boxes)) return false;
        const roi=Array.isArray(packet.roi) && packet.roi.length===4 ? packet.roi : null;
        const ox=roi ? roi[0]*first.width : 0, oy=roi ? roi[1]*first.height : 0;
        const rw=roi ? (roi[2]-roi[0])*first.width : first.width;
        const rh=roi ? (roi[3]-roi[1])*first.height : first.height;
        let tracks=packet.boxes.slice(0,64).flatMap(d=>{
            if(!Array.isArray(d.bbox) || d.bbox.length!==4 || !d.bbox.every(Number.isFinite)) return [];
            const bbox=[
                ox + d.bbox[0]*(rw/packet.width),
                oy + d.bbox[1]*(rh/packet.height),
                ox + d.bbox[2]*(rw/packet.width),
                oy + d.bbox[3]*(rh/packet.height),
            ];
            if(bbox[2]<=bbox[0] || bbox[3]<=bbox[1]) return [];
            const state=d.state ? String(d.state) : null;
            const detail=d.detail ? String(d.detail) : '';
            return [{
                bbox,
                anchorFrame:anchorRef,
                anchorBox:[...bbox],
                label:String(d.label),
                detail,
                score:Number(d.score||0),
                state,
                detected:first.t,
                misses:0,
                stationaryHold:false,
                confirmations:state ? 2 : 1,
            }];
        });
        const aligned=[];
        if(late) {
            if(!tracks.length || tracks.some(track=>!OpenVisionFlow.staticBoxMatches(first,latest,track.bbox)))
                return false;
            tracks=tracks.map(track=>({...track,detected:latest.t}));
        }
        if(!late && latest!==first) tracks=tracks.flatMap(track=>{
            const bbox=OpenVisionFlow.advance(first,latest,track.bbox);
            if(!bbox) return [track];
            aligned.push({...track,bbox});return [];
        });
        for(let i=late ? this.frames.length : index+1;i<this.frames.length;i++) {
            const previous=this.frames[i-1],current=this.frames[i];
            if(current.t-previous.t>500) { tracks=[];break; }
            tracks=tracks.flatMap(track=>{
                const bbox=OpenVisionFlow.advance(previous,current,track.bbox);
                if(bbox) return [{...track,bbox,bridgeAnchor:null}];
                // Bridge 1-2 transient webcam blur frames during delayed replay if persistStationary is enabled
                if(this.persistStationary) {
                    const bridge=track.bridgeAnchor || previous;
                    if(current.t - bridge.t <= 220) {
                        const bridged=OpenVisionFlow.advance(bridge, current, track.bbox);
                        if(bridged) return [{...track, bbox:bridged, bridgeAnchor:null}];
                        return [{...track, bridgeAnchor:bridge}];
                    }
                }
                return [];
            });
        }
        if(this.persistStationary) {
            tracks=tracks.filter(t=>!t.bridgeAnchor);
        }
        tracks.push(...aligned);
        const overlap=(a,b)=>{
            const area=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]))*
                       Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));
            const union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area;
            return union>0 ? area/union : 0;
        };
        const smoothBbox=(freshBox, oldBox)=>{
            if(!this.persistStationary || overlap(freshBox, oldBox)<0.55) return freshBox;
            const shift=Math.hypot((freshBox[0]+freshBox[2])*0.5-(oldBox[0]+oldBox[2])*0.5,
                                   (freshBox[1]+freshBox[3])*0.5-(oldBox[1]+oldBox[3])*0.5);
            if(shift>8) return freshBox;
            const a=this.smoothAlpha;
            return freshBox.map((v,i)=>v*a + oldBox[i]*(1-a));
        };
        const matched=new Set();
        tracks=tracks.map(fresh=>{
            const minSide=Math.min(fresh.bbox[2]-fresh.bbox[0], fresh.bbox[3]-fresh.bbox[1]);
            let best=null, bestOverlap=minSide<14 ? .35 : .48;
            for(const old of this.tracks) {
                if(matched.has(old)) continue;
                const value=overlap(fresh.bbox,old.bbox);
                if(value>bestOverlap) {best=old;bestOverlap=value;}
            }
            if(!best) return fresh;
            matched.add(best);
            const bbox=smoothBbox(fresh.bbox, best.bbox);
            if(fresh.state) return {...fresh, bbox, confirmations:Math.min(3,(best.confirmations||1)+1)};
            if(best.label===fresh.label) return {...fresh, bbox, confirmations:Math.min(3,(best.confirmations||1)+1)};
            const votes=best.pendingLabel===fresh.label ? (best.pendingVotes||0)+1 : 1;
            if(votes>=2) return {...fresh, bbox, confirmations:2};
            return {...best, bbox, misses:1, pendingLabel:fresh.label, pendingVotes:votes};
        });
        const retained=this.tracks.filter(old=>{
            if(matched.has(old)) return false;
            if(tracks.some(fresh=>fresh.label===old.label && overlap(fresh.bbox,old.bbox)>.3)) return false;
            if((old.misses||0) < 1) return true;
            return this._isStationaryPresent(old, latest);
        }).map(old=>({
            ...old,
            misses:(old.misses||0)+1,
            stationaryHold:this._isStationaryPresent(old, latest),
        }));
        this.recovering=this.recovering.filter(item=>item.anchor.seq>packet.seq &&
            !tracks.some(fresh=>fresh.label===item.track.label && overlap(fresh.bbox,item.track.bbox)>.3));
        this.lastAccepted=packet.seq;
        for(const [seq,anchor] of this.captureAnchors) {
            if(seq>packet.seq) break;
            this.captureBufferBytes-=anchor.gray.byteLength;
            this.captureAnchors.delete(seq);
        }
        this.tracks=[...tracks,...retained];
        return true;
    }
};
