/* Sparse patch tracking between server detections. No semantic classification.
   Frame history bounds delayed detections; current visual evidence keeps tracks alive. */
globalThis.OpenVisionFlow = (() => {
    const median = a => [...a].sort((x,y)=>x-y)[Math.floor(a.length/2)];
    function patch(frame, x, y, radius=3) {
        x=Math.round(x); y=Math.round(y);
        if(x<radius || y<radius || x>=frame.width-radius || y>=frame.height-radius) return null;
        const values=[];
        for(let dy=-radius;dy<=radius;dy++) for(let dx=-radius;dx<=radius;dx++)
            values.push(frame.gray[(y+dy)*frame.width+x+dx]);
        const mean=values.reduce((a,b)=>a+b,0)/values.length;
        const centered=values.map(v=>v-mean);
        const energy=Math.sqrt(centered.reduce((a,v)=>a+v*v,0));
        return energy<35 ? null : {values:centered,energy};
    }
    function search(source, target, x, y, options={}) {
        const {radius=8,kernel=3,centerX=x,centerY=y,minimum=.82,margin=.04}=options;
        const template=patch(source,x,y,kernel);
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
            if(energy>=35) {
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
        // Blur before downsampling so odd-pixel motion does not alias fine
        // textures into an unrelated coarse patch.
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
    function match(source,target,x,y) {
        if(source.width<=240) return search(source,target,x,y);
        // Coarse-to-fine search preserves the motion range of HD frames
        // without scanning a large full-resolution window for every feature.
        const coarse=search(half(source),half(target),x/2,y/2,{radius:6,kernel:2,minimum:.3,margin:.02});
        const fine=coarse && search(source,target,x,y,{radius:3,centerX:coarse.x*2,centerY:coarse.y*2});
        // Downsampling can erase the distinctive details of real objects.
        // A failed coarse match is not proof that the full-resolution feature
        // disappeared; verify it at the original scale before dropping it.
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
    function advance(previous,current,box) {
        if(previous.width!==current.width || previous.height!==current.height) return null;
        const [x1,y1,x2,y2]=box;
        // Pens and other slender objects can still provide several reliable
        // features along their length, even when their short side is narrow.
        if(Math.min(x2-x1,y2-y1)<3 || Math.max(x2-x1,y2-y1)<12) return null;
        const points=[];
        for(let gy=1;gy<=8;gy++) for(let gx=1;gx<=8;gx++) {
            const x=Math.round(x1+(x2-x1)*gx/9), y=Math.round(y1+(y2-y1)*gy/9);
            const p=patch(previous,x,y);
            if(p) {
                // Prefer corners over bright edges: an edge has high contrast
                // but cannot uniquely locate motion along its own direction.
                let xx=0,yy=0,xy=0;
                for(let py=-2;py<=2;py++) for(let px=-2;px<=2;px++) {
                    const k=(y+py)*previous.width+x+px;
                    const dx=previous.gray[k+1]-previous.gray[k-1];
                    const dy=previous.gray[k+previous.width]-previous.gray[k-previous.width];
                    xx+=dx*dx;yy+=dy*dy;xy+=dx*dy;
                }
                const corner=(xx+yy-Math.sqrt((xx-yy)**2+4*xy*xy))/2;
                if(corner>100) points.push({x,y,energy:corner});
            }
        }
        points.sort((a,b)=>b.energy-a.energy);
        const selected=[];
        for(const p of points) {
            if(selected.every(q=>Math.hypot(p.x-q.x,p.y-q.y)>5)) selected.push(p);
            if(selected.length===12) break;
        }
        if(selected.length<3) return null;
        const flows=[];
        for(const p of selected) {
            const q=match(previous,current,p.x,p.y);
            if(!q) continue;
            const back=match(current,previous,q.x,q.y);
            if(back && Math.hypot(back.x-p.x,back.y-p.y)<=1.5)
                flows.push({x:p.x,y:p.y,dx:q.x-p.x,dy:q.y-p.y});
        }
        if(flows.length<3 || flows.length<selected.length*.5) return null;
        let dx=median(flows.map(p=>p.dx)),dy=median(flows.map(p=>p.dy));
        let inliers=flows.filter(p=>Math.hypot(p.dx-dx,p.dy-dy)<2.5);
        // Rotation gives different displacement at each corner. Test bounded
        // similarity transforms instead of rejecting those consistent flows.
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
        if(inliers.length<3 || inliers.length<flows.length*.6) return null;
        const ratios=[];
        for(let i=0;i<inliers.length;i++) for(let j=i+1;j<inliers.length;j++) {
            const a=inliers[i],b=inliers[j],distance=Math.hypot(a.x-b.x,a.y-b.y);
            if(distance>10) ratios.push(Math.hypot(a.x+a.dx-b.x-b.dx,a.y+a.dy-b.y-b.dy)/distance);
        }
        const scale=ratios.length ? Math.max(.9,Math.min(1.1,median(ratios))) : 1;
        const cx=(x1+x2)/2+dx,cy=(y1+y2)/2+dy,w=(x2-x1)*scale,h=(y2-y1)*scale;
        if(cx<0 || cy<0 || cx>=current.width || cy>=current.height) return null;
        return [Math.max(0,cx-w/2),Math.max(0,cy-h/2),
                Math.min(current.width,cx+w/2),Math.min(current.height,cy+h/2)];
    }
    return {advance};
})();

globalThis.OpenVisionCameraTrack = class {
    constructor(ttl=15000, recoveryMs=1500) { this.ttl=ttl; this.recoveryMs=recoveryMs; this.stop(); }
    start(epoch) {
        this.epoch=epoch; this.active=true; this.frames=[]; this.tracks=[];this.recovering=[];
        this.lastAccepted=-1;
    }
    stop() { this.start(''); this.active=false; }
    step(frame) {
        const previous=this.frames.at(-1);
        if(previous && frame.seq<=previous.seq) return;
        if(previous && this.active) {
            const pending=this.recovering;this.recovering=[];
            this.tracks=this.tracks.flatMap(track=>{
                if(frame.t-previous.t>500) return [];
                const bbox=OpenVisionFlow.advance(previous,frame,track.bbox);
                if(bbox) return [{...track,bbox}];
                pending.push({track,anchor:previous});return [];
            });
            for(const item of pending) {
                if(frame.t-item.anchor.t>this.recoveryMs) continue;
                if(item.lastAttempt && frame.t-item.lastAttempt<120) {
                    this.recovering.push(item);continue;
                }
                const bbox=OpenVisionFlow.advance(item.anchor,frame,item.track.bbox);
                if(bbox) this.tracks.push({...item.track,bbox,misses:1});
                else this.recovering.push({...item,lastAttempt:frame.t});
            }
        }
        this.frames.push(frame);
        this.frames=this.frames.filter(f=>frame.t-f.t<this.ttl+400).slice(-256);
    }
    accept(packet,now) {
        if(!this.active || packet.epoch!==this.epoch || packet.seq<=this.lastAccepted) return false;
        const index=this.frames.findIndex(f=>f.seq===packet.seq);
        if(index<0 || now-this.frames[index].t>this.ttl) return false;
        const first=this.frames[index];
        if(!(packet.width>0 && packet.height>0) || !Array.isArray(packet.boxes)) return false;
        let tracks=packet.boxes.slice(0,64).flatMap(d=>{
            if(!Array.isArray(d.bbox) || d.bbox.length!==4 || !d.bbox.every(Number.isFinite)) return [];
            const bbox=d.bbox.map((v,i)=>v*(i%2 ? first.height/packet.height : first.width/packet.width));
            if(bbox[2]<=bbox[0] || bbox[3]<=bbox[1]) return [];
            return [{bbox,label:String(d.label),score:Number(d.score||0),detected:first.t,misses:0,confirmations:1}];
        });
        const aligned=[];
        const latest=this.frames.at(-1);
        if(latest!==first) tracks=tracks.flatMap(track=>{
            // Static or slowly moving scene objects can be matched directly
            // to the latest image. Replay history only when this visual match
            // fails, keeping multi-object responses from freezing the UI.
            const bbox=OpenVisionFlow.advance(first,latest,track.bbox);
            if(!bbox) return [track];
            aligned.push({...track,bbox});return [];
        });
        // Replay measured camera motion since capture, rather than putting a
        // delayed server box on a newer, unrelated video frame.
        for(let i=index+1;i<this.frames.length;i++) {
            const previous=this.frames[i-1],current=this.frames[i];
            if(current.t-previous.t>500) { tracks=[];break; }
            tracks=tracks.flatMap(track=>{
                const bbox=OpenVisionFlow.advance(previous,current,track.bbox);
                return bbox ? [{...track,bbox}] : [];
            });
        }
        tracks.push(...aligned);
        // A partial occlusion can make one detector sample miss an object
        // whose visible features are still being tracked. Keep that measured
        // motion for one missed sample only, without renewing semantic age.
        const overlap=(a,b)=>{
            const area=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]))*
                       Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));
            const union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area;
            return union>0 ? area/union : 0;
        };
        // Associate at the current video frame, after latency compensation.
        // One partial view must not rename an established object. Require
        // the same competing label on two consecutive detector updates.
        const matched=new Set();
        tracks=tracks.map(fresh=>{
            let best=null,bestOverlap=.5;
            for(const old of this.tracks) {
                if(matched.has(old)) continue;
                const value=overlap(fresh.bbox,old.bbox);
                if(value>bestOverlap) {best=old;bestOverlap=value;}
            }
            if(!best) return fresh;
            matched.add(best);
            if(best.label===fresh.label) return {...fresh,confirmations:Math.min(3,(best.confirmations||1)+1)};
            const votes=best.pendingLabel===fresh.label ? (best.pendingVotes||0)+1 : 1;
            if(votes>=2) return {...fresh,confirmations:2};
            return {...best,misses:1,pendingLabel:fresh.label,pendingVotes:votes};
        });
        const retained=this.tracks.filter(old=>!matched.has(old) && (old.misses||0)<1 &&
            !tracks.some(fresh=>fresh.label===old.label && overlap(fresh.bbox,old.bbox)>.3))
            .map(old=>({...old,misses:1}));
        this.recovering=this.recovering.filter(item=>item.anchor.seq>packet.seq &&
            !tracks.some(fresh=>fresh.label===item.track.label && overlap(fresh.bbox,item.track.bbox)>.3));
        this.lastAccepted=packet.seq;this.tracks=[...tracks,...retained];return true;
    }
};
