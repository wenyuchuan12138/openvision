/* Browser camera lifecycle, crop-only focus recognition (purges outside boxes & info),
   large centered Magnified Crop Stage (up to 10x zoom with direct hover tooltips),
   click-to-zoom, and hover-only floating tooltips. */
globalThis.installOpenVisionCamera = (root) => {
    if(root._ov) return root._ov;
    const video=root.querySelector('video'), output=document.getElementById('ov-live-result');
    const zoneOverlay=document.getElementById('ov-zone-overlay');
    const zoneHint=document.getElementById('ov-zone-hint');
    const pipBtn=document.getElementById('ov-pip-btn');
    const shell=document.getElementById('ov-canvas-shell');
    const chipsHost=document.getElementById('ov-target-chips');
    const tracker=new OpenVisionCameraTrack(15000, 1500, {persistStationary:true});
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
        pipBtn.textContent=pipOpen ? '收起放大画面' : '展开放大画面';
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

    /* Immediately delete any tracked boxes & recovery candidates outside the active crop box */
    function isInsideNormalizedBox(bbox, refW, refH, normBox) {
        if(!normBox || !refW || !refH) return true;
        const cx=((bbox[0]+bbox[2])*0.5)/refW;
        const cy=((bbox[1]+bbox[3])*0.5)/refH;
        return cx>=normBox[0] && cx<=normBox[2] && cy>=normBox[1] && cy<=normBox[3];
    }
    function pruneOutsideFocus(normBox) {
        const current=tracker.frames.at(-1);
        if(!normBox || !current) return;
        tracker.tracks=tracker.tracks.filter(t=>isInsideNormalizedBox(t.bbox, current.width, current.height, normBox));
        tracker.recovering=tracker.recovering.filter(t=>isInsideNormalizedBox(t.bbox, current.width, current.height, normBox));
        chipHoverIndex=-1;
        lastChips=0;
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
    function drawOutsideSpotlightMask(draw, rx, ry, rw, rh, totalW, totalH) {
        draw.save();
        draw.fillStyle='rgba(10, 18, 28, 0.54)';
        draw.fillRect(0, 0, totalW, Math.max(0, ry));
        draw.fillRect(0, ry+rh, totalW, Math.max(0, totalH-(ry+rh)));
        draw.fillRect(0, ry, Math.max(0, rx), rh);
        draw.fillRect(rx+rw, ry, Math.max(0, totalW-(rx+rw)), rh);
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
            const rx=m.ox + x1*m.rw, ry=m.oy + y1*m.rh, rw=(x2-x1)*m.rw, rh=(y2-y1)*m.rh;
            drawOutsideSpotlightMask(g, rx, ry, rw, rh, zoneOverlay.width, zoneOverlay.height);
            drawFocusRect(g, rx, ry, rw, rh, '仅识别此裁剪区 · '+boostLabel());
        }
        if(zoneHint) {
            if(customFocusBox && video.videoWidth) {
                const pw=Math.round((customFocusBox[2]-customFocusBox[0])*video.videoWidth);
                const ph=Math.round((customFocusBox[3]-customFocusBox[1])*video.videoHeight);
                zoneHint.textContent='仅识别裁剪区（原画 '+pw+'×'+ph+' px · '+boostLabel()+'，框外目标已屏蔽）；在左图重新拖框可换区，双击左图恢复全图';
                zoneHint.style.color='#0f766e';
            } else {
                zoneHint.textContent='按住鼠标拖动可框选远方区域（框选后仅识别并大幅放大该区域；双击左图恢复全画面）';
                zoneHint.style.color='#64748b';
            }
        }
    };
    api.clearFocusBox=()=>{
        customFocusBox=null;
        dragState=null;
        api.clear();
        lastChips=0;
        api.drawZoneOverlay();
    };
    function bindDragSelector(surface, isRightCanvas=false) {
        if(!surface) return;
        surface.addEventListener('pointerdown', e=>{
            if(e.button!==0 || !video.videoWidth) return;
            // On right canvas, if the large centered crop stage is currently covering the view,
            // only start full-frame drag when magnified stage is collapsed or no focus box exists yet.
            if(isRightCanvas && customFocusBox && pipOpen) return;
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
                pipOpen=true;
            }
            if(dragState.moved) {
                const x1=Math.min(dragState.start.x, cur.x), y1=Math.min(dragState.start.y, cur.y);
                const x2=Math.max(dragState.start.x, cur.x), y2=Math.max(dragState.start.y, cur.y);
                dragState.box=[x1, y1, x2, y2];
                pruneOutsideFocus(dragState.box);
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
                pipOpen=true;
                pruneOutsideFocus(customFocusBox);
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
            const targetRect=latestBoxes[i].displayRect || latestBoxes[i].rect;
            const [x1,y1,x2,y2]=targetRect;
            const pad=Math.max(x2-x1,y2-y1)<64 ? 8 : 4;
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
        tracker.rememberCapture(frame);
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
    api.accept=packet=>{
        // Strictly reject any boxes outside the active custom crop box (including in-flight pre-crop responses)
        if(customFocusBox && packet && Array.isArray(packet.boxes) && packet.width && packet.height) {
            packet={
                ...packet,
                boxes:packet.boxes.filter(b=>Array.isArray(b.bbox) && isInsideNormalizedBox(b.bbox, packet.width, packet.height, customFocusBox)),
            };
        }
        const ok=tracker.accept(packet,Date.now());
        if(customFocusBox) pruneOutsideFocus(customFocusBox);
        return ok;
    };
    api.clear=()=>{tracker.tracks=[];tracker.recovering=[];chipHoverIndex=-1;};

    function drawTrackedBox(draw, rect, color, dashed, isActive) {
        const [x1, y1, x2, y2]=rect;
        const bw=Math.max(2, x2-x1), bh=Math.max(2, y2-y1);
        draw.save();
        if(isActive) {
            draw.strokeStyle='#ffffff';
            draw.lineWidth=4.5;
            draw.strokeRect(x1-1, y1-1, bw+2, bh+2);
        }
        draw.strokeStyle=color;
        draw.setLineDash(dashed ? [6,4] : []);
        draw.lineWidth=1.75;
        draw.strokeRect(x1, y1, bw, bh);
        draw.setLineDash([]);
        // Supervision-style corner accents for clean visual lock
        if(!dashed && bw>=16 && bh>=16) {
            const c=Math.min(14, bw*0.26, bh*0.26);
            draw.lineWidth=3.2;
            draw.beginPath();
            draw.moveTo(x1, y1+c); draw.lineTo(x1, y1); draw.lineTo(x1+c, y1);
            draw.moveTo(x2-c, y1); draw.lineTo(x2, y1); draw.lineTo(x2, y1+c);
            draw.moveTo(x1, y2-c); draw.lineTo(x1, y2); draw.lineTo(x1+c, y2);
            draw.moveTo(x2-c, y2); draw.lineTo(x2, y2); draw.lineTo(x2, y2-c);
            draw.stroke();
        }
        draw.restore();
    }
    function computeMagnifierLayout(focusBox) {
        if(!pipOpen || !focusBox || !output.width || !output.height || !video.videoWidth || !video.videoHeight) return null;
        const [fx1, fy1, fx2, fy2]=focusBox;
        if((fx2-fx1)<0.025 || (fy2-fy1)<0.025) return null;
        const vw=video.videoWidth, vh=video.videoHeight;
        const vSx=Math.max(0, Math.min(vw-8, Math.floor(fx1*vw)));
        const vSy=Math.max(0, Math.min(vh-8, Math.floor(fy1*vh)));
        const vSw=Math.max(8, Math.min(vw-vSx, Math.round((fx2-fx1)*vw)));
        const vSh=Math.max(8, Math.min(vh-vSy, Math.round((fy2-fy1)*vh)));

        const cSx=fx1*output.width, cSy=fy1*output.height;
        const cSw=Math.max(8, (fx2-fx1)*output.width), cSh=Math.max(8, (fy2-fy1)*output.height);
        const headerH=28;
        // Expand cropped view up to 84% width x 82% height of the canvas (up to 10x zoom!)
        const maxW=output.width*0.84, maxH=output.height*0.82 - headerH;
        const fitScale=Math.min(10.0, maxW/cSw, maxH/cSh);
        const pw=Math.max(180, Math.round(cSw*fitScale));
        const ph=Math.max(130, Math.round(cSh*fitScale));
        const px=Math.round((output.width - pw) * 0.5);
        const py=Math.round((output.height - (ph + headerH)) * 0.5) + headerH;
        return {vSx, vSy, vSw, vSh, cSx, cSy, cSw, cSh, px, py, pw, ph, headerH, ratioX:pw/cSw, ratioY:ph/cSh, zoom:pw/vSw};
    }

    function drawFocusMagnifier(draw, layout, items, hoverIdx) {
        if(!layout) return;
        const {vSx, vSy, vSw, vSh, px, py, pw, ph, headerH, zoom}=layout;
        draw.save();
        // Dim background behind the large magnified crop stage so focus is 100% on the cropped area
        draw.fillStyle='rgba(8, 15, 26, 0.72)';
        draw.fillRect(0, 0, output.width, output.height);

        draw.shadowColor='rgba(0,0,0,0.65)';
        draw.shadowBlur=18;
        draw.fillStyle='rgba(8, 47, 73, 0.96)';
        draw.fillRect(px-2, py-headerH, pw+4, ph+headerH+2);
        draw.shadowBlur=0;

        draw.strokeStyle='#22d3ee';
        draw.lineWidth=2.5;
        draw.strokeRect(px-1, py-headerH, pw+2, ph+headerH+1);

        draw.font='bold 13px sans-serif';
        draw.fillStyle='#ecfeff';
        const zoomTitle='🔍 仅识别裁剪区（原画 '+vSw+'×'+vSh+' px · 放大 '+Math.max(1, zoom).toFixed(1)+'× · '+boostLabel()+'）';
        draw.fillText(zoomTitle, px+10, py-8, pw-20);

        draw.beginPath();
        draw.rect(px, py, pw, ph);
        draw.clip();
        draw.imageSmoothingEnabled=true;
        draw.imageSmoothingQuality='high';
        draw.drawImage(video, vSx, vSy, vSw, vSh, px, py, pw, ph);

        items.forEach((item, idx)=>{
            if(!item.displayRect) return;
            drawTrackedBox(draw, item.displayRect, item.color, item.uncertain && !item.isViolation, idx===hoverIdx);
        });
        draw.restore();
    }

    function drawBubble(draw, item, idx) {
        const [x1,y1,x2,y2]=item.displayRect || item.rect;
        const [ox1,oy1,ox2,oy2]=item.rect;
        const bw=Math.round(ox2-ox1), bh=Math.round(oy2-oy1);
        const track=item.track;
        const confirmed=(track.confirmations||1)>=2 || track.score>=0.20 || Boolean(customFocusBox);
        const title='#'+(idx+1)+' '+(!confirmed ? '目标 · 类别待确认' :
            track.state ? track.label : track.label+' ('+Math.round(track.score*100)+'%)');
        const lines=[title];
        if(track.detail) lines.push(track.detail);
        lines.push('原画框像素：'+bw+'×'+bh+' px');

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

        draw.fillStyle=item.isViolation ? 'rgba(69, 10, 10, 0.97)' : 'rgba(15, 23, 42, 0.96)';
        draw.strokeStyle=item.isViolation ? '#fde047' : item.color;
        draw.lineWidth=item.isViolation ? 2.2 : 2;
        draw.fillRect(bx,by,cardW,cardH);
        draw.strokeRect(bx,by,cardW,cardH);
        lines.forEach((line,i)=>{
            draw.font=i===0 ? 'bold 14px sans-serif' : (i===1 && item.isViolation ? 'bold 13.5px sans-serif' : '13px sans-serif');
            draw.fillStyle=i===0 ? '#ffffff' : i===lines.length-1 ? '#cbd5e1' : (item.isViolation ? '#fde047' : item.uncertain ? '#fcd34d' : '#6ee7b7');
            draw.fillText(line, bx+padX, by+20+i*lineH, cardW-padX*2);
        });
        draw.restore();
    }

    function updateChips(now) {
        if(!chipsHost || now-lastChips<200) return;
        lastChips=now;
        if(!latestBoxes.length) {
            chipsHost.textContent=customFocusBox
                ? '裁剪区域内暂无目标（框外目标已屏蔽；鼠标移至框上查看说明，左图可随时重框选）'
                : (tracker.active
                    ? '当前画面暂无目标（鼠标移至框上显示说明，按住拖动可框选裁剪区域单独放大识别）'
                    : '移至检测框显示说明，移走消失；单击放大/恢复，拖动可框选裁剪区域');
            return;
        }
        chipsHost.innerHTML='';
        latestBoxes.forEach((item, idx)=>{
            const chip=document.createElement('span');
            const confirmed=(item.track.confirmations||1)>=2 || item.track.score>=0.20 || Boolean(customFocusBox);
            const shortText='#'+(idx+1)+' '+(!confirmed ? '待确认' : item.track.label);
            chip.textContent=shortText;
            const active=chipHoverIndex===idx;
            chip.style.cssText='padding:2px 8px;border-radius:999px;font-size:12px;cursor:pointer;background:'+(active?'#1e293b':'#0f172a')+
                ';color:#f8fafc;border:1.5px solid '+item.color+';';
            chip.onmouseenter=()=>{chipHoverIndex=idx;};
            chip.onmouseleave=()=>{if(chipHoverIndex===idx)chipHoverIndex=-1;};
            chipsHost.appendChild(chip);
        });
    }

    let displayFps=0;
    function paint(now) {
        if(!root.isConnected) {api.shutdown();return;}
        if(video.srcObject && video.readyState>=2 && video.videoWidth) {
            if(now-lastFlow>=67) {observe(video);lastFlow=now;api.drawZoneOverlay();}
            if(output && output.style.display!=='none') {
                if(output.width!==video.videoWidth || output.height!==video.videoHeight) {
                    output.width=video.videoWidth;output.height=video.videoHeight;
                }
                const draw=output.getContext('2d');
                draw.drawImage(video,0,0,output.width,output.height);
                const activeZone=(dragState?.moved && dragState?.box) ? dragState.box : customFocusBox;
                const magLayout=activeZone ? computeMagnifierLayout(activeZone) : null;

                if(activeZone && !magLayout) {
                    const rx=activeZone[0]*output.width, ry=activeZone[1]*output.height;
                    const rw=(activeZone[2]-activeZone[0])*output.width, rh=(activeZone[3]-activeZone[1])*output.height;
                    drawOutsideSpotlightMask(draw, rx, ry, rw, rh, output.width, output.height);
                    drawFocusRect(draw, rx, ry, rw, rh, '仅识别此裁剪区 · '+boostLabel());
                }

                const current=tracker.frames.at(-1);
                latestBoxes=[];
                if(current) {
                    tracker.tracks.forEach((track)=>{
                        // Strictly exclude any track outside activeZone so outside boxes & chips never appear
                        if(activeZone && !isInsideNormalizedBox(track.bbox, current.width, current.height, activeZone)) {
                            return;
                        }
                        const rect=track.bbox.map((v,i)=>v*(i%2 ? output.height/current.height : output.width/current.width));
                        const isViolation=track.state==='violation';
                        const confirmed=(track.confirmations||1)>=2 || track.score>=0.20 || Boolean(customFocusBox);
                        const uncertain=track.state==='uncertain' || (!confirmed && !track.stationaryHold);
                        const color=isViolation ? '#ef4444' : uncertain ? '#f1b543' : '#24e3a4';
                        let displayRect=rect;
                        if(magLayout) {
                            const lx1=magLayout.px + (rect[0]-magLayout.cSx)*magLayout.ratioX;
                            const ly1=magLayout.py + (rect[1]-magLayout.cSy)*magLayout.ratioY;
                            const lx2=magLayout.px + (rect[2]-magLayout.cSx)*magLayout.ratioX;
                            const ly2=magLayout.py + (rect[3]-magLayout.cSy)*magLayout.ratioY;
                            displayRect=[
                                Math.max(magLayout.px, lx1),
                                Math.max(magLayout.py, ly1),
                                Math.min(magLayout.px+magLayout.pw, lx2),
                                Math.min(magLayout.py+magLayout.ph, ly2),
                            ];
                        }
                        latestBoxes.push({track, rect, displayRect, color, uncertain, isViolation});
                    });
                }

                const hoverIdx=!dragState && (chipHoverIndex>=0 && chipHoverIndex<latestBoxes.length ? chipHoverIndex : hitTest(pointer))>=0
                    ? (chipHoverIndex>=0 && chipHoverIndex<latestBoxes.length ? chipHoverIndex : hitTest(pointer)) : -1;

                if(magLayout) {
                    drawFocusMagnifier(draw, magLayout, latestBoxes, hoverIdx);
                } else {
                    latestBoxes.forEach((item, idx)=>{
                        drawTrackedBox(draw, item.rect, item.color, item.uncertain && !item.isViolation, idx===hoverIdx);
                    });
                }

                if(hoverIdx>=0 && hoverIdx<latestBoxes.length) {
                    drawBubble(draw, latestBoxes[hoverIdx], hoverIdx);
                }

                updateChips(now);
                paintCount++;
                if(now-lastPaint>=1000) {
                    displayFps=Math.round(paintCount*1000/(now-lastPaint));
                    lastPaint=now;paintCount=0;
                }
                const label=document.getElementById('ov-track-status');
                const status=tracker.active ? '实时跟踪：'+latestBoxes.length+' 个目标'+(customFocusBox?'（仅裁剪区）':'') : '预览中，识别已暂停';
                const text=status+(displayFps ? ' · 画面 '+displayFps+' 帧/秒' : '');
                if(label && label.textContent!==text) label.textContent=text;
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
