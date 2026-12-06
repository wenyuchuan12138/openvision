/* Browser camera lifecycle, full-frame 1:1 far-range capture, click-to-zoom,
   and hover-only floating tooltips (hide immediately on mouseleave). */
globalThis.installOpenVisionCamera = (root) => {
    if(root._ov) return root._ov;
    const video=root.querySelector('video'), output=document.getElementById('ov-live-result');
    const shell=document.getElementById('ov-canvas-shell');
    const chipsHost=document.getElementById('ov-target-chips');
    const tracker=new OpenVisionCameraTrack();
    const small=document.createElement('canvas'), hiCanvas=document.createElement('canvas'), sample=document.createElement('canvas');
    const ctx=small.getContext('2d',{willReadFrequently:true});
    const hiCtx=hiCanvas.getContext('2d',{willReadFrequently:true});
    let sequence=0,raf=0,lastFlow=0,lastPaint=0,lastChips=0,paintCount=0;
    let pointer=null, chipHoverIndex=-1, latestBoxes=[], zoomed=false;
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
    function setZoom(next) {
        zoomed=Boolean(next);
        if(!shell || !output) return;
        if(zoomed) {
            shell.style.cssText='position:fixed;inset:0;z-index:9999;background:rgba(15,23,42,0.88);backdrop-filter:blur(3px);display:flex;align-items:center;justify-content:center;padding:20px;box-sizing:border-box;cursor:zoom-out;margin:0';
            output.style.cssText='box-sizing:border-box;display:block;width:92vw;height:88vh;margin:0;object-fit:contain;background:#14202c;border-radius:12px;cursor:zoom-out';
        } else {
            shell.style.cssText='margin:0;padding:0';
            output.style.cssText='box-sizing:border-box;display:block;width:100%;height:380px;margin:0;object-fit:contain;background:#14202c;border-radius:12px;cursor:zoom-in';
        }
    }
    function canvasCoords(event) {
        if(!output || !output.width || !output.height) return null;
        const rect=output.getBoundingClientRect();
        if(!rect.width || !rect.height) return null;
        const scale=Math.min(rect.width/output.width, rect.height/output.height);
        const rw=output.width*scale, rh=output.height*scale;
        const ox=(rect.width-rw)/2, oy=(rect.height-rh)/2;
        const x=(event.clientX-rect.left-ox)/scale, y=(event.clientY-rect.top-oy)/scale;
        if(x<0 || y<0 || x>output.width || y>output.height) return null;
        return {x, y};
    }
    function hitTest(pt) {
        if(!pt || !latestBoxes.length) return -1;
        let bestIdx=-1, bestArea=Infinity;
        for(let i=0;i<latestBoxes.length;i++) {
            const [x1,y1,x2,y2]=latestBoxes[i].rect;
            const pad=Math.max(x2-x1,y2-y1)<64 ? 8 : 3;
            if(pt.x>=x1-pad && pt.x<=x2+pad && pt.y>=y1-pad && pt.y<=y2+pad) {
                const area=Math.max(1,(x2-x1)*(y2-y1));
                if(area<bestArea) {bestArea=area;bestIdx=i;}
            }
        }
        return bestIdx;
    }
    if(output) {
        output.style.cursor='zoom-in';
        output.addEventListener('mousemove', e=>{
            pointer=canvasCoords(e);
            output.style.cursor=hitTest(pointer)>=0 ? 'pointer' : (zoomed ? 'zoom-out' : 'zoom-in');
        });
        output.addEventListener('mouseleave', ()=>{pointer=null;});
    }
    if(shell) {
        shell.addEventListener('click', ()=>{
            setZoom(!zoomed);
        });
    }

    api.sync=()=>{
        if(root.dataset.active==='true') tracker.start(root.dataset.epoch);
        else tracker.stop();
        chipHoverIndex=-1;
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
            const capW=Math.max(maxWidth, 1600), capH=capW>=1600 ? 1080 : capW*.75;
            const scale=Math.min(1,capW/sw,capH/sh);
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
    api.clear=()=>{tracker.tracks=[];tracker.recovering=[];chipHoverIndex=-1;};

    function drawBubble(draw, item, idx) {
        const [x1,y1,x2,y2]=item.rect;
        const bw=Math.round(x2-x1), bh=Math.round(y2-y1);
        const track=item.track;
        const title='#'+(idx+1)+' '+((track.confirmations||1)<2 ? '目标 · 类别待确认' :
            track.state ? track.label : track.label+' ('+Math.round(track.score*100)+'%)');
        const lines=[title];
        if(track.detail) lines.push(track.detail);
        lines.push('框像素：'+bw+'×'+bh+' px');

        draw.save();
        draw.font='14px sans-serif';
        const padX=12, lineH=20;
        const cardW=Math.min(output.width-16, Math.max(...lines.map(t=>draw.measureText(t).width))+padX*2);
        const cardH=lines.length*lineH+14;
        const cx=(x1+x2)/2;
        const bx=Math.max(8, Math.min(output.width-cardW-8, cx-cardW/2));
        const above=y1-cardH-16>=8;
        const by=above ? y1-cardH-16 : Math.min(output.height-cardH-8, y2+16);

        draw.strokeStyle=item.color;draw.lineWidth=1.5;
        draw.beginPath();
        draw.moveTo(cx, above ? y1 : y2);
        draw.lineTo(Math.max(bx+10, Math.min(bx+cardW-10, cx)), above ? by+cardH : by);
        draw.stroke();

        draw.fillStyle='rgba(15, 23, 42, 0.93)';
        draw.strokeStyle=item.color;draw.lineWidth=2;
        draw.fillRect(bx,by,cardW,cardH);
        draw.strokeRect(bx,by,cardW,cardH);
        lines.forEach((line,i)=>{
            draw.font=i===0 ? 'bold 14px sans-serif' : '13px sans-serif';
            draw.fillStyle=i===0 ? '#ffffff' : i===lines.length-1 ? '#94a3b8' : '#e2e8f0';
            draw.fillText(line, bx+padX, by+20+i*lineH, cardW-padX*2);
        });
        draw.restore();
    }

    function updateChips(now) {
        if(!chipsHost || now-lastChips<250) return;
        lastChips=now;
        if(!latestBoxes.length) {
            chipsHost.textContent=tracker.active ? '当前画面暂无目标（鼠标移至框上显示说明，单击画面可放大/恢复）' : '鼠标移至检测框显示浮动说明，移走消失；单击画面可放大/恢复';
            return;
        }
        chipsHost.innerHTML='';
        latestBoxes.forEach((item, idx)=>{
            const chip=document.createElement('span');
            const shortText='#'+(idx+1)+' '+((item.track.confirmations||1)<2 ? '待确认' : item.track.label);
            chip.textContent=shortText;
            const active=chipHoverIndex===idx;
            chip.style.cssText='padding:2px 8px;border-radius:999px;font-size:12px;cursor:pointer;background:'+(active?'#1e293b':'#0f172a')+
                ';color:#f8fafc;border:1.5px solid '+item.color+';';
            chip.onmouseenter=()=>{chipHoverIndex=idx;};
            chip.onmouseleave=()=>{if(chipHoverIndex===idx)chipHoverIndex=-1;};
            chipsHost.appendChild(chip);
        });
    }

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
                    const inset=3;
                    const rx=Math.max(inset, roi[0]*output.width), ry=Math.max(inset, roi[1]*output.height);
                    const rw=Math.min(output.width-inset*2, (roi[2]-roi[0])*output.width);
                    const rh=Math.min(output.height-inset*2, (roi[3]-roi[1])*output.height);
                    draw.save();
                    draw.strokeStyle='rgba(56, 189, 248, 0.72)';draw.lineWidth=2;draw.setLineDash([8,6]);
                    draw.strokeRect(rx,ry,rw,rh);
                    draw.font='13px sans-serif';draw.fillStyle='rgba(15,23,42,0.78)';
                    draw.fillRect(rx+6,ry+6,156,22);
                    draw.fillStyle='#bae6fd';draw.fillText('1:1 全画面远距增强中',rx+12,ry+21);
                    draw.restore();
                }
                const current=tracker.frames.at(-1);
                latestBoxes=[];
                if(current) {
                    tracker.tracks.forEach((track)=>{
                        const rect=track.bbox.map((v,i)=>v*(i%2 ? output.height/current.height : output.width/current.width));
                        const isViolation=track.state==='violation';
                        const uncertain=track.state==='uncertain' || track.misses || (track.confirmations||1)<2;
                        const color=isViolation ? '#ef4444' : uncertain ? '#f1b543' : '#24e3a4';
                        latestBoxes.push({track, rect, color, uncertain, isViolation});
                    });
                    const hoverIdx=chipHoverIndex>=0 && chipHoverIndex<latestBoxes.length ? chipHoverIndex : hitTest(pointer);

                    latestBoxes.forEach((item, idx)=>{
                        const [x1,y1,x2,y2]=item.rect;
                        const bw=x2-x1, bh=y2-y1;
                        const isActive=idx===hoverIdx;
                        draw.save();
                        if(isActive) {
                            draw.strokeStyle='#ffffff';draw.lineWidth=4.5;
                            draw.strokeRect(x1-1,y1-1,bw+2,bh+2);
                        }
                        draw.strokeStyle=item.color;
                        draw.setLineDash(item.uncertain && !item.isViolation ? [6,4] : []);
                        draw.lineWidth=(bw<72 || bh<64) ? 2 : 2.5;
                        draw.strokeRect(x1,y1,bw,bh);
                        draw.setLineDash([]);
                        draw.restore();
                    });
                    if(hoverIdx>=0 && hoverIdx<latestBoxes.length) {
                        drawBubble(draw, latestBoxes[hoverIdx], hoverIdx);
                    }
                }
                updateChips(now);
                paintCount++;
                if(now-lastPaint>=1000) {
                    const label=document.getElementById('ov-track-status');
                    if(label) label.textContent=(tracker.active ? '实时跟踪：'+tracker.tracks.length+' 个目标（移至框上看说明）' : '预览中，识别已暂停')+
                        ' · 画面 '+Math.round(paintCount*1000/(now-lastPaint))+' 帧/秒';
                    lastPaint=now;paintCount=0;
                }
            }
        }
        raf=requestAnimationFrame(paint);
    }
    api.run=()=>{if(!raf)raf=requestAnimationFrame(paint);};
    api.shutdown=()=>{
        setZoom(false);
        cancelAnimationFrame(raf);raf=0;tracker.stop();
        if(video.srcObject)video.srcObject.getTracks().forEach(t=>t.stop());
        video.pause();video.srcObject=null;
        if(output)output.getContext('2d').clearRect(0,0,output.width,output.height);
        if(chipsHost)chipsHost.textContent='摄像头已关闭';
    };
    window.addEventListener('pagehide',api.shutdown,{once:true});
    const observer=new MutationObserver(()=>{if(!root.isConnected){api.shutdown();observer.disconnect();}});
    observer.observe(document.body,{childList:true,subtree:true});
    root._ov=api;return api;
};
