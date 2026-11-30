/* Browser camera lifecycle, 1:1 ROI zoom capture, high-res small-object tracking,
   and construction compliance state display. */
globalThis.installOpenVisionCamera = (root) => {
    if(root._ov) return root._ov;
    const video=root.querySelector('video'), output=document.getElementById('ov-live-result');
    const tracker=new OpenVisionCameraTrack();
    const small=document.createElement('canvas'), hiCanvas=document.createElement('canvas'), sample=document.createElement('canvas');
    const ctx=small.getContext('2d',{willReadFrequently:true});
    const hiCtx=hiCanvas.getContext('2d',{willReadFrequently:true});
    let sequence=0,raf=0,lastFlow=0,lastPaint=0,paintCount=0;
    const api={tracker};
    function parseRoi() {
        const raw=(root.dataset.roi||'').trim();
        if(!raw) return null;
        const parts=raw.split(',').map(Number);
        return (parts.length===4 && parts.every(Number.isFinite) && parts[2]>parts[0] && parts[3]>parts[1]) ? parts : null;
    }
    function toGray(context, source, sx, sy, sw, sh, dw, dh) {
        context.drawImage(source, sx, sy, sw, sh, 0, 0, dw, dh);
        const rgba=context.getImageData(0,0,dw,dh).data;
        const gray=new Uint8Array(dw*dh);
        for(let i=0;i<gray.length;i++) gray[i]=(rgba[i*4]*77+rgba[i*4+1]*150+rgba[i*4+2]*29)>>8;
        return gray;
    }
    api.sync=()=>{
        if(root.dataset.active==='true') tracker.start(root.dataset.epoch);
        else tracker.stop();
        if(video.srcObject) {
            const spec=(video.videoWidth&&video.videoHeight)?('（'+video.videoWidth+'×'+video.videoHeight+'）'):'';
            root.querySelector('.camera-status').textContent=
                (tracker.active ? '摄像头已开启，正在识别' : '摄像头预览中，识别已暂停')+spec;
        }
    };
    api.sync();
    function observe(source,t=Date.now()) {
        const width=source.videoWidth||source.width,height=source.videoHeight||source.height;
        small.width=320;small.height=Math.max(1,Math.round(320*height/width));
        const gray=toGray(ctx,source,0,0,width,height,small.width,small.height);
        let hi=null;
        if(width>=640) {
            const hiW=Math.min(960,width), hiH=Math.max(1,Math.round(hiW*height/width));
            hiCanvas.width=hiW;hiCanvas.height=hiH;
            hi={width:hiW,height:hiH,gray:toGray(hiCtx,source,0,0,width,height,hiW,hiH)};
        }
        const frame={width:small.width,height:small.height,gray,hi,t,seq:++sequence};
        tracker.step(frame);return frame;
    }
    api.capture=(maxWidth)=>{
        if(!tracker.active || !video.srcObject || video.readyState<2 || !video.videoWidth) return '';
        const vw=video.videoWidth, vh=video.videoHeight;
        const captured_ms=Date.now(), frame=observe(video,captured_ms);
        const roi=parseRoi();
        if(roi) {
            const sx=Math.round(roi[0]*vw), sy=Math.round(roi[1]*vh);
            const sw=Math.max(32,Math.round((roi[2]-roi[0])*vw)), sh=Math.max(32,Math.round((roi[3]-roi[1])*vh));
            const scale=Math.min(1,1920/sw,1080/sh);
            sample.width=Math.max(1,Math.round(sw*scale));sample.height=Math.max(1,Math.round(sh*scale));
            sample.getContext('2d').drawImage(video,sx,sy,sw,sh,0,0,sample.width,sample.height);
            return JSON.stringify({epoch:tracker.epoch,seq:frame.seq,captured_ms,roi,
                image:sample.toDataURL('image/jpeg',.90)});
        }
        const maxH = maxWidth>=1600 ? 1080 : maxWidth*.75;
        const scale=Math.min(1,maxWidth/vw,maxH/vh);
        sample.width=Math.round(vw*scale);sample.height=Math.round(vh*scale);
        sample.getContext('2d').drawImage(video,0,0,sample.width,sample.height);
        const quality=maxWidth===480 ? .65 : maxWidth===640 ? .75 : maxWidth>=1600 ? .90 : .85;
        return JSON.stringify({epoch:tracker.epoch,seq:frame.seq,captured_ms,
            image:sample.toDataURL('image/jpeg',quality)});
    };
    api.accept=packet=>tracker.accept(packet,Date.now());
    api.clear=()=>{tracker.tracks=[];tracker.recovering=[];};
    function paint(now) {
        if(!root.isConnected) {api.shutdown();return;}
        if(video.srcObject && video.readyState>=2 && video.videoWidth) {
            if(now-lastFlow>=67) {observe(video);lastFlow=now;}
            if(output && output.style.display!=='none') {
                if(output.width!==video.videoWidth || output.height!==video.videoHeight) {
                    output.width=video.videoWidth;output.height=video.videoHeight;
                }
                const draw=output.getContext('2d');draw.drawImage(video,0,0,output.width,output.height);
                const roi=parseRoi();
                if(roi) {
                    const rx=roi[0]*output.width, ry=roi[1]*output.height;
                    const rw=(roi[2]-roi[0])*output.width, rh=(roi[3]-roi[1])*output.height;
                    draw.save();
                    draw.strokeStyle='#38bdf8';draw.lineWidth=2;draw.setLineDash([8,6]);
                    draw.strokeRect(rx,ry,rw,rh);
                    draw.font='14px sans-serif';draw.fillStyle='rgba(15,23,42,0.78)';
                    draw.fillRect(rx,Math.max(0,ry-22),150,22);
                    draw.fillStyle='#bae6fd';draw.fillText('1:1 原画远距关注区',rx+6,Math.max(15,ry-6));
                    draw.restore();
                }
                const current=tracker.frames.at(-1);
                if(current) for(const track of tracker.tracks) {
                    const [x1,y1,x2,y2]=track.bbox.map((v,i)=>v*(i%2 ? output.height/current.height : output.width/current.width));
                    const isViolation=track.state==='violation';
                    const uncertain=track.state==='uncertain' || track.misses || (track.confirmations||1)<2;
                    draw.strokeStyle=isViolation ? '#ef4444' : uncertain ? '#f1b543' : '#24e3a4';
                    draw.setLineDash(uncertain && !isViolation ? [6,4] : []);
                    draw.lineWidth=3;draw.strokeRect(x1,y1,x2-x1,y2-y1);draw.setLineDash([]);
                    const label=(track.confirmations||1)<2 ? '目标 · 类别待确认' :
                        track.state ? track.label+(track.misses ? ' · 跟踪复核' : '') :
                        track.label+(track.misses ? ' · 跟踪待复核' : ' '+Math.round(track.score*100)+'%');
                    draw.font='16px sans-serif';
                    const textWidth=Math.min(output.width,draw.measureText(label).width+12);
                    const tx=Math.max(0,Math.min(x1,output.width-textWidth));
                    const ty=Math.max(20,Math.min(y1,output.height));
                    draw.fillStyle=isViolation ? '#450a0a' : uncertain ? '#3b2f0b' : '#102d27';
                    draw.fillRect(tx,ty-20,textWidth,20);
                    draw.fillStyle='#ffffff';draw.fillText(label,tx+6,ty-5,textWidth-12);
                }
                paintCount++;
                if(now-lastPaint>=1000) {
                    const label=document.getElementById('ov-track-status');
                    if(label) label.textContent=(tracker.active ? '实时跟踪：'+tracker.tracks.length+' 个目标' : '预览中，识别已暂停')+
                        ' · 画面 '+Math.round(paintCount*1000/(now-lastPaint))+' 帧/秒';
                    lastPaint=now;paintCount=0;
                }
            }
        }
        raf=requestAnimationFrame(paint);
    }
    api.run=()=>{if(!raf)raf=requestAnimationFrame(paint);};
    api.shutdown=()=>{
        cancelAnimationFrame(raf);raf=0;tracker.stop();
        if(video.srcObject)video.srcObject.getTracks().forEach(t=>t.stop());
        video.pause();video.srcObject=null;
        if(output)output.getContext('2d').clearRect(0,0,output.width,output.height);
    };
    window.addEventListener('pagehide',api.shutdown,{once:true});
    const observer=new MutationObserver(()=>{if(!root.isConnected){api.shutdown();observer.disconnect();}});
    observer.observe(document.body,{childList:true,subtree:true});
    root._ov=api;return api;
};
