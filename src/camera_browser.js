/* Browser camera lifecycle and local display. Detection requests contain one
   sampled image; responses carry boxes rather than a second compressed video. */
globalThis.installOpenVisionCamera = (root) => {
    if(root._ov) return root._ov;
    const video=root.querySelector('video'), output=document.getElementById('ov-live-result');
    const tracker=new OpenVisionCameraTrack();
    const small=document.createElement('canvas'), sample=document.createElement('canvas');
    const ctx=small.getContext('2d',{willReadFrequently:true});
    let sequence=0,raf=0,lastFlow=0,lastPaint=0,paintCount=0;
    const api={tracker};
    api.sync=()=>{
        if(root.dataset.active==='true') tracker.start(root.dataset.epoch);
        else tracker.stop();
        if(video.srcObject) root.querySelector('.camera-status').textContent=
            tracker.active ? '摄像头已开启，正在识别' : '摄像头预览中，识别已暂停';
    };
    api.sync();
    function observe(source,t=Date.now()) {
        const width=source.videoWidth||source.width,height=source.videoHeight||source.height;
        small.width=320;small.height=Math.max(1,Math.round(320*height/width));
        ctx.drawImage(source,0,0,small.width,small.height);
        const rgba=ctx.getImageData(0,0,small.width,small.height).data;
        const gray=new Uint8Array(small.width*small.height);
        for(let i=0;i<gray.length;i++) gray[i]=(rgba[i*4]*77+rgba[i*4+1]*150+rgba[i*4+2]*29)>>8;
        const frame={width:small.width,height:small.height,gray,t,seq:++sequence};
        tracker.step(frame);return frame;
    }
    api.capture=(maxWidth)=>{
        if(!tracker.active || !video.srcObject || video.readyState<2 || !video.videoWidth) return '';
        const scale=Math.min(1,maxWidth/video.videoWidth,(maxWidth*.75)/video.videoHeight);
        sample.width=Math.round(video.videoWidth*scale);sample.height=Math.round(video.videoHeight*scale);
        sample.getContext('2d').drawImage(video,0,0,sample.width,sample.height);
        const captured_ms=Date.now(),frame=observe(sample,captured_ms);
        return JSON.stringify({epoch:tracker.epoch,seq:frame.seq,captured_ms,
            image:sample.toDataURL('image/jpeg',maxWidth===480 ? .65 : maxWidth===640 ? .75 : .85)});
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
                const current=tracker.frames.at(-1);
                if(current) for(const track of tracker.tracks) {
                    const [x1,y1,x2,y2]=track.bbox.map((v,i)=>v*(i%2 ? output.height/current.height : output.width/current.width));
                    const uncertain=track.misses || (track.confirmations||1)<2;
                    draw.strokeStyle=uncertain ? '#f1b543' : '#24e3a4';
                    draw.setLineDash(uncertain ? [6,4] : []);
                    draw.lineWidth=3;draw.strokeRect(x1,y1,x2-x1,y2-y1);draw.setLineDash([]);
                    const label=(track.confirmations||1)<2 ? '目标 · 类别待确认' :
                        track.label+(track.misses ? ' · 跟踪待复核' : ' '+Math.round(track.score*100)+'%');
                    draw.font='16px sans-serif';
                    const textWidth=Math.min(output.width,draw.measureText(label).width+12);
                    const tx=Math.max(0,Math.min(x1,output.width-textWidth));
                    const ty=Math.max(20,Math.min(y1,output.height));
                    draw.fillStyle='#102d27';draw.fillRect(tx,ty-20,textWidth,20);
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
