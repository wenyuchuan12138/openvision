/* Browser camera lifecycle, user-drawn custom focus box (1:1 native sensor crop),
   live Picture-in-Picture magnifier loupe (auto-opens on every new drag),
   click-to-zoom, and hover-only floating tooltips. */
globalThis.installOpenVisionCamera = (root) => {
    if(root._ov) return root._ov;
    const video=root.querySelector('video'), output=document.getElementById('ov-live-result');
    const zoneOverlay=document.getElementById('ov-zone-overlay');
    const zoneHint=document.getElementById('ov-zone-hint');
    const pipBtn=document.getElementById('ov-pip-btn');
    const shell=document.getElementById('ov-canvas-shell');
    const chipsHost=document.getElementById('ov-target-chips');
    const tracker=new OpenVisionCameraTrack();
    const small=document.createElement('canvas'), hiCanvas=document.createElement('canvas');
    const sample=document.createElement('canvas'), focusCanvas=document.createElement('canvas');
    const ctx=small.getContext('2d',{willReadFrequently:true});
    const hiCtx=hiCanvas.getContext('2d',{willReadFrequently:true});
    let sequence=0,raf=0,lastFlow=0,lastPaint=0,lastChips=0,paintCount=0;
    let pointer=null, chipHoverIndex=-1, latestBoxes=[], zoomed=false;
    let customFocusBox=null, dragState=null, suppressNextZoomClick=false, pipOpen=true;
    const api={tracker};

    const BOOST_LABELS={
        standard:'标准增强 2×',
        sr_sahi:'Swin2SR+SAHI',
        deep:'Swin2SR+SAHI',
        ultra_sr:'4×超分微距',
        ultra:'4×超分微距',
    };
    function boostLabel() {
        return BOOST_LABELS[root.dataset.boost||'sr_sahi']||'Swin2SR+SAHI';
    }
    function syncPipButton() {
        if(!pipBtn) return;
        const hasBox=Boolean(customFocusBox || (dragState?.moved && dragState?.box));
        pipBtn.style.display=hasBox ? 'inline-block' : 'none';
        pipBtn.textContent=pipOpen ? '收起放大窗' : '展开放大窗';
        pipBtn.style.background=pipOpen ? '#ecfeff' : '#f1f5f9';
        pipBtn.style.color=pipOpen ? '#0e7490' : '#475569';
    }
    if(pipBtn) {
        pipBtn.addEventListener('click', e=>{
            e.stopPropagation();
            pipOpen=!pipOpen;
            syncPipButton();
        });
    }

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
    function contentMetrics(element) {
        if(!element || !video.videoWidth || !video.videoHeight) return null;
        const rect=element.getBoundingClientRect();
        if(!rect.width || !rect.height) return null;
        const vw=video.videoWidth, vh=video.videoHeight;
        const scale=Math.min(rect.width/vw, rect.height/vh);
        const rw=vw*scale, rh=vh*scale;
        const ox=(rect.width-rw)/2, oy=(rect.height-rh)/2;
        return {rect, vw, vh, scale, rw, rh, ox, oy};
    }
    function normalizedVideoPoint(event, element) {
        const m=contentMetrics(element);
        if(!m) return null;
        const nx=(event.clientX-m.rect.left-m.ox)/m.rw;
        const ny=(event.clientY-m.rect.top-m.oy)/m.rh;
        return {
            x:Math.max(0, Math.min(1, nx)),
            y:Math.max(0, Math.min(1, ny)),
            px:event.clientX,
            py:event.clientY,
        };
    }
    function drawFocusRect(draw, rx, ry, rw, rh, labelText) {
        draw.save();
        draw.fillStyle='rgba(34, 211, 238, 0.08)';
        draw.fillRect(rx, ry, rw, rh);
        draw.strokeStyle='#22d3ee';
        draw.lineWidth=2;
        draw.setLineDash([7, 5]);
        draw.strokeRect(rx, ry, rw, rh);
        draw.setLineDash([]);
        const c=Math.min(14, rw/3, rh/3);
        draw.lineWidth=3;
        draw.beginPath();
        draw.moveTo(rx,ry+c);draw.lineTo(rx,ry);draw.lineTo(rx+c,ry);
        draw.moveTo(rx+rw-c,ry);draw.lineTo(rx+rw,ry);draw.lineTo(rx+rw,ry+c);
        draw.moveTo(rx,ry+rh-c);draw.lineTo(rx,ry+rh);draw.lineTo(rx+c,ry+rh);
        draw.moveTo(rx+rw-c,ry+rh);draw.lineTo(rx+rw,ry+rh);draw.lineTo(rx+rw,ry+rh-c);
        draw.stroke();
        if(labelText) {
            draw.font='bold 12.5px sans-serif';
            const tw=draw.measureText(labelText).width+14;
            const ty=ry>=26 ? ry-24 : ry+4;
            draw.fillStyle='rgba(8, 47, 73, 0.90)';
            draw.fillRect(rx, ty, tw, 22);
            draw.fillStyle='#a5f3fc';
            draw.fillText(labelText, rx+7, ty+15);
        }
        draw.restore();
    }
    api.drawZoneOverlay=()=>{
        syncPipButton();
        if(!zoneOverlay) return;
        const rect=zoneOverlay.getBoundingClientRect();
        if(rect.width && rect.height && (zoneOverlay.width!==Math.round(rect.width) || zoneOverlay.height!==Math.round(rect.height))) {
            zoneOverlay.width=Math.round(rect.width);
            zoneOverlay.height=Math.round(rect.height);
        }
        const g=zoneOverlay.getContext('2d');
        g.clearRect(0, 0, zoneOverlay.width, zoneOverlay.height);
        const activeBox=(dragState?.moved && dragState?.box) ? dragState.box : customFocusBox;
        const m=contentMetrics(zoneOverlay);
        if(activeBox && m) {
            const [x1,y1,x2,y2]=activeBox;
            drawFocusRect(
                g,
                m.ox + x1*m.rw,
                m.oy + y1*m.rh,
                (x2-x1)*m.rw,
                (y2-y1)*m.rh,
                '框选强度区 · '+boostLabel()
            );
        }
        if(zoneHint) {
            if(customFocusBox && video.videoWidth) {
                const pw=Math.round((customFocusBox[2]-customFocusBox[0])*video.videoWidth);
                const ph=Math.round((customFocusBox[3]-customFocusBox[1])*video.videoHeight);
                zoneHint.textContent='已启用框选强度区（原画 '+pw+'×'+ph+' px · '+boostLabel()+'）；再次拖框可直接更换区域，双击左图清除';
                zoneHint.style.color='#0f766e';
            } else {
                zoneHint.textContent='按住鼠标拖动可框出远方重点区域（放大小像素目标；全画面仍保持识别）';
                zoneHint.style.color='#64748b';
            }
        }
    };
    api.clearFocusBox=()=>{
        customFocusBox=null;
        dragState=null;
        api.drawZoneOverlay();
    };
    function bindDragSelector(surface, isRightCanvas=false) {
        if(!surface) return;
        surface.addEventListener('pointerdown', e=>{
            if(e.button!==0 || !video.videoWidth) return;
            const pt=normalizedVideoPoint(e, surface);
            if(!pt) return;
            dragState={surface, start:pt, moved:false, box:null};
            try { surface.setPointerCapture(e.pointerId); } catch(_) {}
        });
        surface.addEventListener('pointermove', e=>{
            if(!dragState || dragState.surface!==surface) return;
            const cur=normalizedVideoPoint(e, surface);
            if(!cur) return;
            if(Math.hypot(cur.px-dragState.start.px, cur.py-dragState.start.py)>=6) {
                dragState.moved=true;
                pipOpen=true; // Re-enable magnifier immediately when dragging a new box!
            }
            if(dragState.moved) {
                const x1=Math.min(dragState.start.x, cur.x), y1=Math.min(dragState.start.y, cur.y);
                const x2=Math.max(dragState.start.x, cur.x), y2=Math.max(dragState.start.y, cur.y);
                dragState.box=[x1, y1, x2, y2];
                api.drawZoneOverlay();
            }
        });
        const finish=e=>{
            if(!dragState || dragState.surface!==surface) return;
            const state=dragState;
            dragState=null;
            try { surface.releasePointerCapture(e.pointerId); } catch(_) {}
            if(state.moved && state.box && (state.box[2]-state.box[0])>=0.03 && (state.box[3]-state.box[1])>=0.03) {
                customFocusBox=state.box.map(v=>Number(v.toFixed(4)));
                pipOpen=true; // Every new crop unconditionally opens/refreshes the magnifier!
                if(isRightCanvas) suppressNextZoomClick=true;
            }
            api.drawZoneOverlay();
        };
        surface.addEventListener('pointerup', finish);
        surface.addEventListener('pointercancel', ()=>{dragState=null;api.drawZoneOverlay();});
        if(!isRightCanvas) {
            surface.addEventListener('dblclick', ()=>{api.clearFocusBox();});
        }
    }
    bindDragSelector(zoneOverlay, false);
    bindDragSelector(output, true);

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
            if(dragState) return;
            pointer=canvasCoords(e);
            output.style.cursor=hitTest(pointer)>=0 ? 'pointer' : (zoomed ? 'zoom-out' : 'zoom-in');
        });
        output.addEventListener('mouseleave', ()=>{pointer=null;});
    }
    if(shell) {
        shell.addEventListener('click', ()=>{
            if(suppressNextZoomClick) { suppressNextZoomClick=false; return; }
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
        api.drawZoneOverlay();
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
    function buildFocusExtras(vw, vh) {
        if(!customFocusBox) return {};
        const [fx1,fy1,fx2,fy2]=customFocusBox;
        const sx=Math.max(0, Math.min(vw-8, Math.floor(fx1*vw)));
        const sy=Math.max(0, Math.min(vh-8, Math.floor(fy1*vh)));
        const sw=Math.max(8, Math.min(vw-sx, Math.round((fx2-fx1)*vw)));
        const sh=Math.max(8, Math.min(vh-sy, Math.round((fy2-fy1)*vh)));
        const capScale=Math.min(1, 960/sw, 960/sh);
        focusCanvas.width=Math.max(8, Math.round(sw*capScale));
        focusCanvas.height=Math.max(8, Math.round(sh*capScale));
        focusCanvas.getContext('2d').drawImage(video, sx, sy, sw, sh, 0, 0, focusCanvas.width, focusCanvas.height);
        return {
            focus_box: customFocusBox,
            focus_boost: root.dataset.boost || 'sr_sahi',
            focus_image: focusCanvas.toDataURL('image/jpeg', .85),
        };
    }
    api.capture=(maxWidth)=>{
        if(!tracker.active || !video.srcObject || video.readyState<2 || !video.videoWidth) return '';
        const vw=video.videoWidth, vh=video.videoHeight;
        const captured_ms=Date.now(), frame=observe(video,captured_ms);
        const roi=parseRoi();
        const focusExtras=buildFocusExtras(vw, vh);
        if(roi) {
            const sx=Math.round(roi[0]*vw), sy=Math.round(roi[1]*vh);
            const sw=Math.max(32,Math.round((roi[2]-roi[0])*vw)), sh=Math.max(32,Math.round((roi[3]-roi[1])*vh));
            const capW=Math.max(maxWidth, 1600), capH=capW>=1600 ? 1080 : capW*.75;
            const scale=Math.min(1,capW/sw,capH/sh);
            sample.width=Math.max(1,Math.round(sw*scale));sample.height=Math.max(1,Math.round(sh*scale));
            sample.getContext('2d').drawImage(video,sx,sy,sw,sh,0,0,sample.width,sample.height);
            return JSON.stringify({epoch:tracker.epoch,seq:frame.seq,captured_ms,roi,
                image:sample.toDataURL('image/jpeg',.88), ...focusExtras});
        }
        const maxH = maxWidth>=1600 ? 1080 : maxWidth*.75;
        const scale=Math.min(1,maxWidth/vw,maxH/vh);
        sample.width=Math.round(vw*scale);sample.height=Math.round(vh*scale);
        sample.getContext('2d').drawImage(video,0,0,sample.width,sample.height);
        const quality=maxWidth===480 ? .65 : maxWidth===640 ? .75 : maxWidth>=1600 ? .88 : .82;
        return JSON.stringify({epoch:tracker.epoch,seq:frame.seq,captured_ms,
            image:sample.toDataURL('image/jpeg',quality), ...focusExtras});
    };
    api.accept=packet=>tracker.accept(packet,Date.now());
    api.clear=()=>{tracker.tracks=[];tracker.recovering=[];chipHoverIndex=-1;};

    /* --- Picture-in-Picture Magnifier Loupe (Always Refreshes on Any New Crop) --- */
    function drawFocusMagnifier(draw, focusBox, items) {
        if(!pipOpen || !focusBox || !output.width || !output.height || !video.videoWidth || !video.videoHeight) return;
        const [fx1, fy1, fx2, fy2]=focusBox;
        if((fx2-fx1)<0.025 || (fy2-fy1)<0.025) return;
        const vw=video.videoWidth, vh=video.videoHeight;
        const vSx=Math.max(0, Math.min(vw-8, Math.floor(fx1*vw)));
        const vSy=Math.max(0, Math.min(vh-8, Math.floor(fy1*vh)));
        const vSw=Math.max(8, Math.min(vw-vSx, Math.round((fx2-fx1)*vw)));
        const vSh=Math.max(8, Math.min(vh-vSy, Math.round((fy2-fy1)*vh)));

        const cSx=fx1*output.width, cSy=fy1*output.height;
        const cSw=Math.max(8, (fx2-fx1)*output.width), cSh=Math.max(8, (fy2-fy1)*output.height);
        // Fit comfortably inside 40%x44% of canvas so even wide crops show a crisp Picture-in-Picture window
        const maxW=output.width*0.40, maxH=output.height*0.44;
        const fitScale=Math.min(5.0, maxW/cSw, maxH/cSh);
        const pw=Math.max(120, Math.round(cSw*fitScale));
        const ph=Math.max(90, Math.round(cSh*fitScale));
        const displayRatio=(pw/cSw);
        const margin=14, headerH=24;
        const placeLeft=(fx2>0.58 && fy1<0.50);
        const px=placeLeft ? margin : Math.max(margin, output.width-pw-margin);
        const py=margin+headerH;

        draw.save();
        draw.shadowColor='rgba(0,0,0,0.55)';
        draw.shadowBlur=12;
        draw.fillStyle='rgba(8, 47, 73, 0.94)';
        draw.fillRect(px-2, py-headerH, pw+4, ph+headerH+2);
        draw.shadowBlur=0;

        draw.strokeStyle='#22d3ee';
        draw.lineWidth=2;
        draw.strokeRect(px-1, py-headerH, pw+2, ph+headerH+1);

        draw.font='bold 12px sans-serif';
        draw.fillStyle='#ecfeff';
        const zoomTitle='🔍 框选放大视窗（'+vSw+'×'+vSh+' px · '+boostLabel()+'）';
        draw.fillText(zoomTitle, px+6, py-7, pw-12);

        draw.beginPath();
        draw.rect(px, py, pw, ph);
        draw.clip();
        draw.imageSmoothingEnabled=true;
        draw.imageSmoothingQuality='high';
        draw.drawImage(video, vSx, vSy, vSw, vSh, px, py, pw, ph);

        items.forEach((item, idx)=>{
            const [bx1, by1, bx2, by2]=item.rect;
            if(bx2<cSx || bx1>cSx+cSw || by2<cSy || by1>cSy+cSh) return;
            const lx=px + (bx1-cSx)*displayRatio, ly=py + (by1-cSy)*displayRatio;
            const lw=(bx2-bx1)*displayRatio, lh=(by2-by1)*displayRatio;
            draw.strokeStyle=item.color;
            draw.lineWidth=2;
            draw.strokeRect(lx, ly, lw, lh);
            const tag='#'+(idx+1)+' '+((item.track.confirmations||1)<2 ? '待确认' : item.track.label);
            draw.font='bold 11.5px sans-serif';
            const tw=Math.min(pw-4, draw.measureText(tag).width+10);
            const ty=ly>=py+18 ? ly-18 : Math.min(py+ph-18, ly+lh+2);
            draw.fillStyle='rgba(15, 23, 42, 0.88)';
            draw.fillRect(Math.max(px, lx), ty, tw, 17);
            draw.fillStyle='#f8fafc';
            draw.fillText(tag, Math.max(px, lx)+5, ty+12.5, tw-8);
        });
        draw.restore();
    }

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
            chipsHost.textContent=tracker.active
                ? '当前画面暂无目标（鼠标移至框上显示说明，按住拖动可随时框选/重框选远方区域放大识别）'
                : '移至检测框显示说明，移走消失；单击放大/恢复，拖动可框选远方增强区';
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
            if(now-lastFlow>=67) {observe(video);lastFlow=now;api.drawZoneOverlay();}
            if(output && output.style.display!=='none') {
                if(output.width!==video.videoWidth || output.height!==video.videoHeight) {
                    output.width=video.videoWidth;output.height=video.videoHeight;
                }
                const draw=output.getContext('2d');draw.drawImage(video,0,0,output.width,output.height);
                const activeZone=(dragState?.moved && dragState?.box) ? dragState.box : customFocusBox;
                if(activeZone) {
                    drawFocusRect(
                        draw,
                        activeZone[0]*output.width,
                        activeZone[1]*output.height,
                        (activeZone[2]-activeZone[0])*output.width,
                        (activeZone[3]-activeZone[1])*output.height,
                        '框选强度区 · '+boostLabel()
                    );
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
                    const hoverIdx=!dragState && (chipHoverIndex>=0 && chipHoverIndex<latestBoxes.length ? chipHoverIndex : hitTest(pointer))>=0
                        ? (chipHoverIndex>=0 && chipHoverIndex<latestBoxes.length ? chipHoverIndex : hitTest(pointer)) : -1;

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
                    if(activeZone) {
                        drawFocusMagnifier(draw, activeZone, latestBoxes);
                    }
                    if(hoverIdx>=0 && hoverIdx<latestBoxes.length) {
                        drawBubble(draw, latestBoxes[hoverIdx], hoverIdx);
                    }
                } else if(activeZone) {
                    drawFocusMagnifier(draw, activeZone, []);
                }
                updateChips(now);
                paintCount++;
                if(now-lastPaint>=1000) {
                    const label=document.getElementById('ov-track-status');
                    if(label) label.textContent=(tracker.active ? '实时跟踪：'+tracker.tracks.length+' 个目标'+(customFocusBox?' · 框选增强中':'') : '预览中，识别已暂停')+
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
        dragState=null;
        cancelAnimationFrame(raf);raf=0;tracker.stop();
        if(video.srcObject)video.srcObject.getTracks().forEach(t=>t.stop());
        video.pause();video.srcObject=null;
        if(output)output.getContext('2d').clearRect(0,0,output.width,output.height);
        if(zoneOverlay)zoneOverlay.getContext('2d').clearRect(0,0,zoneOverlay.width,zoneOverlay.height);
        if(chipsHost)chipsHost.textContent='摄像头已关闭';
    };
    window.addEventListener('pagehide',api.shutdown,{once:true});
    const observer=new MutationObserver(()=>{if(!root.isConnected){api.shutdown();observer.disconnect();}});
    observer.observe(document.body,{childList:true,subtree:true});
    root._ov=api;return api;
};
