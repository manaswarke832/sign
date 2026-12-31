"use strict";
/* SignGuard · Offline browser edition. No external scripts or network requests.
   This entire function is also run in a worker during folder training. */
function engine() {
  const W=128, H=64, names=["Random forest","MLP","Linear SVM","Gradient boosting","Soft voting"];
  const clamp=(v,a=0,b=1)=>Math.min(b,Math.max(a,v));
  const sigmoid=v=>1/(1+Math.exp(-clamp(v,-32,32)));
  const range=n=>Array.from({length:n},(_,i)=>i);
  const zero=n=>Array(n).fill(0);
  const unit=a=>{let r=0;for(const v of a)r+=v*v;r=Math.sqrt(r)||1;return a.map(v=>Math.round(v/r*10000)/10000)};
  const dot=(a,b)=>{let v=0;for(let i=0;i<a.length;i++)v+=a[i]*b[i];return v};
  const rel=(a,b)=>Math.abs(a-b)/(Math.abs(a)+Math.abs(b)+1e-6);
  const avg=a=>a.reduce((s,n)=>s+n,0)/Math.max(1,a.length);
  function parse(files,order="first") {
    const rows=[], unknown=[], counts=new Map();
    let rejected=0;
    for(const file of files) {
      const parts=(file.webkitRelativePath||file.name).replaceAll("\\","/").split("/");
      const name=parts.pop(), paths=parts.map(p=>p.toLowerCase());
      const index=paths.findLastIndex(p=>p==="full_org"||p==="full_forg");
      if(index<0||name.startsWith("."))continue;
      if(!/\.(png|bmp|jpe?g|webp)$/i.test(name)){if(/\.(tiff?|gif|heic|jfif)$/i.test(name))rejected++;continue}
      const nums=name.replace(/\.[^.]+$/,"").match(/\d+/g)||[];
      let id=order==="folder"?(parts.length>index+1?parts.at(-1):null):nums.length>=2?nums[order==="first"?0:nums.length-1]:null;
      if(!id){unknown.push(name);continue}
      id=id.replace(/^0+(?=\d)/,"");
      const type=paths[index]==="full_org"?"org":"forg";
      const item=counts.get(id)||{id,org:0,forg:0};item[type]++;counts.set(id,item);
      rows.push({id,type,file});
    }
    rows.sort((a,b)=>a.id.localeCompare(b.id,"en",{numeric:true})||a.type.localeCompare(b.type)||a.file.name.localeCompare(b.file.name,"en",{numeric:true}));
    return {rows,unknown,rejected,counts:[...counts.values()]};
  }
  function makeCanvas(w,h){
    if(typeof OffscreenCanvas!=="undefined")return new OffscreenCanvas(w,h);
    const c=document.createElement("canvas");c.width=w;c.height=h;return c;
  }
  async function extract(file){
    if(file.size>16*1024*1024)throw Error("Image exceeds 16 MB.");
    const image=await createImageBitmap(file);
    try{
      const s=Math.min(1,640/Math.max(image.width,image.height)),w=Math.round(image.width*s),h=Math.round(image.height*s);
      if(w<10||h<5||image.width*image.height>24000000)throw Error("Choose a clear signature image up to 24 megapixels.");
      const ctx=makeCanvas(w,h).getContext("2d",{willReadFrequently:true});
      ctx.fillStyle="white";ctx.fillRect(0,0,w,h);ctx.drawImage(image,0,0,w,h);
      return describe(ctx.getImageData(0,0,w,h).data,w,h);
    }finally{image.close?.()}
  }
  function describe(pixels,w,h){
    const n=w*h,hist=zero(256),gray=new Uint8Array(n);
    let total=0;
    for(let i=0;i<n;i++){
      const v=(77*pixels[4*i]+150*pixels[4*i+1]+29*pixels[4*i+2])>>8;
      gray[i]=v;hist[v]++;total+=v;
    }
    let sum=0,weight=0,best=0,cut=0;
    for(let i=0;i<255;i++){
      sum+=hist[i]*i;weight+=hist[i];
      if(!weight||weight===n)continue;
      const v=weight*(n-weight)*(sum/weight-(total-sum)/(n-weight))**2;
      if(v>best){best=v;cut=i}
    }
    if(best<5*n*n)throw Error("Too little contrast. Use dark ink on plain paper.");
    let edge=0;
    for(let x=0;x<w;x++)edge+=(gray[x]<=cut)+(gray[n-w+x]<=cut);
    for(let y=0;y<h;y++)edge+=(gray[y*w]<=cut)+(gray[(y+1)*w-1]<=cut);
    const invert=edge>w+h,bin=new Uint8Array(n);
    for(let i=0;i<n;i++)bin[i]=Number((gray[i]<=cut)!==invert);
    let x0=w,y0=h,x1=0,y1=0,ink=0;
    // Exclude isolated dots before tight cropping. Pad rather than distort the aspect ratio.
    const clean=new Uint8Array(n);
    for(let y=0;y<h;y++)for(let x=0;x<w;x++){
      const i=y*w+x;if(!bin[i])continue;
      if(!((x&&bin[i-1])||(x<w-1&&bin[i+1])||bin[i-w]||bin[i+w]||bin[i-w-1]||bin[i+w+1]))continue;
      clean[i]=1;ink++;x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);
    }
    const cw=x1-x0+1,ch=y1-y0+1;
    if(ink<16||cw<6||ch<3||ink/(cw*ch)>.66)throw Error("No isolated signature found. Crop the image and try again.");
    const scale=Math.min((W-6)/cw,(H-6)/ch),fx=(W-scale*cw)/2,fy=(H-scale*ch)/2;
    const m=new Float32Array(W*H);
    // Area resampling preserves thin strokes from large scanned images.
    for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){
      if(!clean[y*w+x])continue;
      const ax=(x-x0)*scale+fx,ay=(y-y0)*scale+fy;
      for(let j=Math.floor(ay);j<ay+scale;j++)for(let k=Math.floor(ax);k<ax+scale;k++)
        m[j*W+k]+=(Math.min(k+1,ax+scale)-Math.max(k,ax))*(Math.min(j+1,ay+scale)-Math.max(j,ay));
    }
    const grid=zero(128),hog=zero(1024),lbp=zero(10),proj=zero(48),orient=zero(8),geom=zero(8);
    const around=[-W-1,-W,-W+1,1,W+1,W,W-1,-1];
    let volume=0,perimeter=0,ends=0,junctions=0,mx=0,my=0,xx=0,yy=0;
    for(let y=1;y<H-1;y++)for(let x=1;x<W-1;x++){
      const i=y*W+x,c=m[i],block=(y>>3)*16+(x>>3);
      const dx=m[i+1]-m[i-1],dy=m[i+W]-m[i-W],mag=Math.hypot(dx,dy);
      if(mag>.001){
        const angle=((Math.atan2(dy,dx)/Math.PI+1)*8)%8,lo=Math.floor(angle),a=angle-lo;
        hog[8*block+lo]+=mag*(1-a);hog[8*block+(lo+1)%8]+=mag*a;
        orient[lo]+=mag;perimeter+=mag;
      }
      if(c<.025)continue;
      grid[block]+=c;proj[x>>2]+=c;proj[32+(y>>2)]+=c;
      volume+=c;mx+=x*c;my+=y*c;xx+=x*x*c;yy+=y*y*c;
      let prev=m[i-1]>=c,t=0,ones=0,nb=0;
      for(const offset of around){
        const q=m[i+offset]>=c;ones+=+q;t+=+(prev!==q);prev=q;nb+=+(m[i+offset]>.22);
      }
      lbp[t<=2?ones:9]++; if(c>.22){ends+=+(nb===1);junctions+=+(nb>=5&&nb<=7)}
    }
    if(volume<4)throw Error("Insufficient ink.");
    geom.splice(0,8,cw/ch,ink/(cw*ch),perimeter/volume,ends,junctions/volume,
        Math.sqrt(Math.max(0,xx/volume-(mx/volume)**2))/W,Math.sqrt(Math.max(0,yy/volume-(my/volume)**2))/H,my/volume/H);
    return {grid:unit(grid),hog:unit(hog),lbp:unit(lbp),proj:unit(proj),orient:unit(orient),geom:geom.map(v=>+v.toFixed(5))};
  }
  function compare(a,b){
    const x=[dot(a.hog,b.hog),dot(a.grid,b.grid),dot(a.lbp,b.lbp),dot(a.proj,b.proj),dot(a.orient,b.orient)];
    for(let i=0;i<8;i++)x.push(rel(a.geom[i],b.geom[i]));
    for(let i=0;i<10;i++)x.push(Math.abs(a.lbp[i]-b.lbp[i]));
    // HOG similarity on a two-row by four-column partition.
    const aa=zero(8),bb=zero(8),ab=zero(8);
    for(let i=0;i<1024;i++){
      const zone=(i>>9)*4+((i>>5)&3),u=a.hog[i],v=b.hog[i];
      aa[zone]+=u*u;bb[zone]+=v*v;ab[zone]+=u*v;
    }
    for(let i=0;i<8;i++)x.push(aa[i]+bb[i]===0?1:ab[i]/Math.sqrt(aa[i]*bb[i]+1e-10));
    return x;
  }
  // All sampling uses a fixed seed and a sorted manifest.
  function generator(seed){
    return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
  }
  function shuffle(a,rand){
    for(let i=a.length-1;i>0;i--){const j=Math.floor(rand()*(i+1));[a[i],a[j]]=[a[j],a[i]]}
    return a;
  }
  function pairs(writers,rand){
    const out=[];
    for(const writer of writers){
      const {org,forg}=writer,others=writers.filter(w=>w!==writer);
      const possible=[];
      for(let i=0;i<org.length;i++)for(let j=i+1;j<org.length;j++)possible.push([i,j]);
      const chosen=shuffle(possible,rand).slice(0,Math.min(84,Math.max(12,Math.floor(4500/writers.length))));
      const pick=a=>a[Math.floor(rand()*a.length)];
      chosen.forEach(([i,j],k)=>{
        out.push({x:compare(org[i],org[j]),y:1});
        const wrong=k%3===2&&others.length?pick(pick(others).org):pick(forg);
        out.push({x:compare(pick(org),wrong),y:0});
      });
    }
    return shuffle(out,rand);
  }
  function normalize(x,s){return x.map((v,i)=>clamp((v-s.mean[i])/s.sd[i],-5,5))}
  function fit(rows,rand,progress){
    const D=rows[0].x.length,N=rows.length,mean=zero(D),sd=zero(D);
    for(const {x} of rows)for(let i=0;i<D;i++)mean[i]+=x[i]/N;
    for(const {x} of rows)for(let i=0;i<D;i++)sd[i]+=(x[i]-mean[i])**2/N;
    const scale={mean,sd:sd.map(x=>Math.max(0.0001,Math.sqrt(x)))};
    const X=rows.map(r=>normalize(r.x,scale)),y=rows.map(r=>r.y),ids=range(N);
    progress("Fitting random forest",53);
    // Bootstrap trees, random feature subsets and randomized Gini splits.
    function grow(a,depth){
      const n=a.length,sum=a.reduce((s,i)=>s+y[i],0),leaf=(sum+1)/(n+2);
      if(depth===7||n<8||sum===0||sum===n)return leaf;
      let best=sum*sum/n+1e-7,idx=-1,cut;
      const dims=shuffle(range(D),rand).slice(0,6);
      for(const d of dims)for(let k=0;k<6;k++){
        const t=(X[a[Math.floor(rand()*n)]][d]+X[a[Math.floor(rand()*n)]][d])/2;
        let left=0,pos=0;
        for(const i of a)if(X[i][d]<=t){left++;pos+=y[i]}
        if(left<3||n-left<3)continue;
        const q=pos*pos/left+(sum-pos)**2/(n-left);
        if(q>best){best=q;idx=d;cut=t}
      }
      if(idx<0)return leaf;
      const l=[],r=[];for(const i of a)(X[i][idx]<=cut?l:r).push(i);
      return [idx,cut,grow(l,depth+1),grow(r,depth+1)];
    }
    const forest=range(48).map(()=>grow(range(Math.min(N,2200)).map(()=>Math.floor(rand()*N)),0));
    progress("Training neural network",64);
    const hidden=16,weights=range(hidden).map(()=>range(D).map(()=>(rand()-.5)*.35));
    const bias=zero(hidden),last=range(hidden).map(()=>(rand()-.5)*.4);
    let intercept=0;
    // One tanh hidden layer, binary cross-entropy, SGD with L2 penalty.
    for(let epoch=0;epoch<26;epoch++){
      const lr=.022/(1+epoch*.15);
      for(const i of shuffle(ids,rand)){
        const x=X[i],h=weights.map((w,j)=>Math.tanh(dot(w,x)+bias[j]));
        const err=sigmoid(dot(h,last)+intercept)-y[i];
        for(let j=0;j<hidden;j++){
          const delta=err*last[j]*(1-h[j]**2),w=weights[j];
          last[j]-=lr*(err*h[j]+.0008*last[j]);bias[j]-=lr*delta;
          for(let d=0;d<D;d++)w[d]-=lr*(delta*x[d]+.0008*w[d]);
        }
        intercept-=lr*err;
      }
    }
    progress("Fitting linear SVM",72);
    const svm=zero(D);let offset=0;
    for(let e=0;e<30;e++)for(const i of shuffle(ids,rand)){
      const lr=.017/(1+.5*e),label=y[i]*2-1;
      const step=label*(dot(svm,X[i])+offset)<1?lr*label:0;
      for(let j=0;j<D;j++)svm[j]=svm[j]*(1-lr*.005)+step*X[i][j];
      offset+=step;
    }
    progress("Fitting gradient boosting",76);
    // Logistic loss gradient boosting, least-squares regression stumps.
    const boosts=[],scores=zero(N),ordered=range(D).map(d=>range(N).sort((a,b)=>X[a][d]-X[b][d]));
    for(let e=0;e<72;e++){
      const residual=scores.map((v,i)=>y[i]-sigmoid(v)),sum=residual.reduce((a,b)=>a+b,0);
      let best=-Infinity,split;
      for(let d=0;d<D;d++){
        let L=0;const order=ordered[d];
        for(let j=1;j<N;j++){
          L+=residual[order[j-1]];
          if(j<3||N-j<3||X[order[j-1]][d]===X[order[j]][d])continue;
          const gain=L*L/j+(sum-L)**2/(N-j);
          if(gain>best){best=gain;split=[d,(X[order[j-1]][d]+X[order[j]][d])/2,.48*L/j,.48*(sum-L)/(N-j)]}
        }
      }
      if(!split)break;
      boosts.push(split);
      for(let i=0;i<N;i++)scores[i]+=X[i][split[0]]<=split[1]?split[2]:split[3];
    }
    return {scale,forest,weights,bias,last,intercept,svm,offset,boosts};
  }
  function predict(m,raw){
    const x=normalize(raw,m.scale);
    let rf=0;
    for(let node of m.forest){
      while(Array.isArray(node))node=node[x[node[0]]<=node[1]?2:3];
      rf+=node;
    }
    const mlp=sigmoid(dot(m.weights.map((w,i)=>Math.tanh(dot(w,x)+m.bias[i])),m.last)+m.intercept);
    const svm=sigmoid(dot(x,m.svm)+m.offset);
    let gb=0;for(const [d,t,a,b] of m.boosts)gb+=x[d]<=t?a:b;
    const result=[rf/m.forest.length,mlp,svm,sigmoid(gb)];
    return [...result,avg(result)];
  }
  function rank(model,query){
    const results=model.gallery.map(w=>{
      const ranked=w.refs.map(f=>{
        const x=compare(f,query);return {raw:x,p:predict(model.fit,x)};
      }).sort((a,b)=>b.p[4]-a.p[4]).slice(0,2);
      return {id:w.id,scores:names.map((_,i)=>avg(ranked.map(a=>a.p[i]))),features:ranked[0].raw.slice(0,5)};
    }).sort((a,b)=>b.scores[4]-a.scores[4]);
    const first=results[0],score=first.scores[4];
    return {...first,score,gap:score-results[1].scores[4]};
  }
  function decide(m,r){
    if(m.reviewOnly)return "Uncertain";
    if(r.score>=m.threshold&&r.gap>=m.margin)return "Genuine";
    return r.score>=m.threshold-.06?"Uncertain":"Forged / no match";
  }
  function report(rows,yes){
    let tn=0,fp=0,fn=0,tp=0;
    for(const row of rows){const y=yes(row);if(row.y){if(y)tp++;else fn++}else if(y)fp++;else tn++}
    const ratio=(x,n)=>n?x/n:null;
    return {cm:[tn,fp,fn,tp],values:[ratio(tp+tn,rows.length),ratio(tp,tp+fp),ratio(tp,tp+fn),ratio(2*tp,2*tp+fp+fn),ratio(fp,tn+fp),ratio(fn,fn+tp)]};
  }
  async function train(rows,progress){
    const groups=new Map(),seen=new Map(),rand=generator(1407);
    let failed=0,duplicates=0,firstFailure="";
    progress("Extracting stroke and texture features",0);
    for(let i=0;i<rows.length;i++){
      if(i%10===0){progress("Reading image "+(i+1)+" of "+rows.length,Math.round(i/rows.length*48));if(typeof document!=="undefined")await new Promise(r=>setTimeout(r,0))}
      const {id,file,type}=rows[i];
      let f;
      try{f=await extract(file)}catch(err){failed++;firstFailure||=err.message;continue}
      const digest=await crypto.subtle.digest("SHA-256",new TextEncoder().encode(JSON.stringify(f)));
      const tag=Array.from(new Uint8Array(digest)).join(".");
      if(seen.has(tag)){
        if(seen.get(tag)!==id+"/"+type)throw Error("Identical processed images have conflicting labels or writers. Check "+file.name+".");
        duplicates++;continue;
      }
      seen.set(tag,id+"/"+type);
      if(!groups.has(id))groups.set(id,{id,org:[],forg:[]});
      groups.get(id)[type].push(f);
    }
    const writers=shuffle([...groups.values()].filter(w=>w.org.length>=4&&w.forg.length>=2),rand);
    if(writers.length<6)throw Error("Only "+writers.length+" eligible writers after removing "+duplicates+" duplicates and "+failed+" unreadable images. Need 6 or more, each with 4 genuine and 2 forged images. "+firstFailure);
    const n=Math.max(2,Math.round(writers.length*.16));
    const test=writers.slice(0,n),valid=writers.slice(n,2*n),training=writers.slice(2*n);
    const gallery=writers.map(w=>{
      shuffle(w.org,rand);shuffle(w.forg,rand);
      const k=Math.min(4,Math.max(2,Math.floor(w.org.length/3)));
      return {id:w.id,refs:w.org.slice(0,k)};
    });
    progress("Building balanced comparison pairs",50);
    const data=pairs(training,rand);
    const model={version:1,fit:fit(data,rand,progress),gallery,margin:.025,
      stats:{writers:writers.length,train:training.length,val:n,test:n,pairs:data.length,
        org:writers.reduce((s,w)=>s+w.org.length,0),forg:writers.reduce((s,w)=>s+w.forg.length,0),
        excluded:groups.size-writers.length,duplicates,failed,references:gallery.reduce((s,w)=>s+w.refs.length,0)}};
    function probes(list,phase,start){
      const out=[];
      for(let i=0;i<list.length;i++){
        progress(phase+" · writer "+(i+1)+" of "+list.length,start+Math.floor(9*i/list.length));
        const w=list[i],refs=gallery.find(r=>r.id===w.id).refs;
        for(const type of ["org","forg"]){
          const samples=type==="org"?w.org.slice(refs.length):w.forg;
          for(const f of samples.slice(0,30)){
            const r=rank(model,f);out.push({score:r.score,gap:r.gap,correct:r.id===w.id,y:type==="org"});
          }
        }
      }
      return out;
    }
    const calibration=probes(valid,"Calibrating threshold",81);
    const pos=calibration.filter(r=>r.y),neg=calibration.filter(r=>!r.y);
    let best=-Infinity;
    // Choose both rejection boundaries on validation writers. Penalize wrong writer
    // acceptances as well as false accepts. Test writers never tune these values.
    for(const margin of [.05,.03,.02,.01,.005,.001]){
      for(let t=99;t>=1;t--){
        const yes=r=>r.score>=t/100&&r.gap>=margin;
        const right=pos.filter(r=>yes(r)&&r.correct).length/pos.length;
        const wrong=pos.filter(r=>yes(r)&&!r.correct).length/pos.length;
        // Reject operating points with frequent wrong identities or false accepts.
        const far=neg.filter(yes).length/neg.length;
        if(wrong>.05||far>.05||right===0)continue;
        const objective=right-2*wrong-far;
        if(objective>best+1e-8){model.threshold=t/100;model.margin=margin;best=objective}
      }
    }
    if(!Number.isFinite(best)){
      model.threshold=.95;model.margin=.05;model.reviewOnly=true;
    }
    const rowScores=pairs(test,rand).map(({x,y})=>({y,p:predict(model.fit,x)}));
    model.pair=names.map((_,j)=>report(rowScores,r=>r.p[j]>=.5));
    model.stats.testPairs=rowScores.length;
    const held=probes(test,"Testing gallery",90),good=held.filter(r=>r.y),accepted=r=>decide(model,r)==="Genuine";
    model.search=report(held,accepted);
    Object.assign(model.stats,{probes:held.length,uncertain:held.filter(r=>decide(model,r)==="Uncertain").length,
      correct:good.filter(r=>accepted(r)&&r.correct).length/good.length,wrong:good.filter(r=>accepted(r)&&!r.correct).length});
    progress("Preparing results",100);
    return model;
  }
  return {parse,extract,describe,train,decide,rank,names,report,compare};
}
const ML=engine();
const $=id=>document.getElementById(id);
const escapeHTML=v=>String(v).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const icon=id=>'<svg aria-hidden="true"><use href="#'+id+'"/></svg>';
const dateText=when=>new Date(when).toLocaleString("en-IN",{dateStyle:"medium",timeStyle:"short"});
const pct=n=>n==null?"—":(Math.max(0,Math.min(1,n))*100).toFixed(1)+"%";
const gapText=n=>(n*100).toFixed(1)+" pp";
const labels=["Edge orientation","Ink distribution","Local texture","Stroke projections","Direction histogram"];
const note=(text,kind="error")=>{$("notice").innerHTML=text?'<div class="'+kind+'">'+escapeHTML(text)+'</div>':""};
function download(blob,filename){
  const u=URL.createObjectURL(blob),a=document.createElement("a");
  a.href=u;a.download=filename;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),30000);
}
function ask(title,text,label){
  const modal=$("confirmBox");$("confirmTitle").textContent=title;$("confirmText").textContent=text;$("yes").textContent=label;
  modal.returnValue="cancel";modal.showModal();
  return new Promise(ok=>modal.addEventListener("close",()=>ok(modal.returnValue==="yes"),{once:true}));
}
// Illustration and generated practice handwriting. No genuine signer's image is bundled.
function inkPath(ctx,id=0,v=0,forged=false){
  const rad=(i)=>Math.sin((id+3)*64.84+i*15.73),wig=i=>Math.cos(v*1.82+i)*(forged?15:2.8);
  const path=new Path2D();
  path.moveTo(18,125);
  path.bezierCurveTo(62+rad(2)*20,2+wig(1),106+rad(1)*28,8,66+wig(7),106);
  path.bezierCurveTo(34,177,11,115,67,89+rad(8)*23);
  let x=67;
  for(let i=0;i<7;i++){
    let height=42+rad(i+3)*31+wig(i),base=98+rad(i+6)*16+wig(i+1);
    let d=27+rad(i+12)*9;
    path.bezierCurveTo(x+13,base-20,x+21+wig(i),base-height*1.4,x+13,base-height);
    path.bezierCurveTo(x-4,base-8,x+7,base+20,x+d,base-5);
    x+=d;
  }
  path.quadraticCurveTo(285,60+wig(2),316,42+rad(3)*28);
  path.moveTo(42,137+wig(2));path.quadraticCurveTo(151,107+rad(5)*20,304,111+rad(3)*22+wig(4));
  ctx.lineWidth=3.4+Math.sin(v)*.55;ctx.lineJoin="round";ctx.lineCap="round";ctx.stroke(path);
}
function illustrate(){
  const c=$("illustration"),g=c.getContext("2d");g.scale(2,2);
  for(let i=0;i<38;i++){
    g.beginPath();g.moveTo(-25,145+i*6);
    g.bezierCurveTo(130,10+i*6,344,525-i*6,605,130+i*3);
    g.strokeStyle="rgba(216,218,255,.17)";g.lineWidth=.8;g.stroke();
  }
  g.fillStyle="#e3dcff";
  for(const [x,y,r] of [[426,66,9],[88,100,5],[65,307,8],[471,132,4],[198,53,3],[470,333,6]]) {
    g.beginPath();g.moveTo(x-r,y);g.quadraticCurveTo(x,y,x,y-r*1.6);g.quadraticCurveTo(x,y,x+r,y);g.quadraticCurveTo(x,y,x,y+r*1.6);g.quadraticCurveTo(x,y,x-r,y);g.fill();
  }
  g.save();g.translate(280,214);g.rotate(-.105);
  const box=(x,y,w,h,r,fill)=>{g.beginPath();g.roundRect(x,y,w,h,r);g.fillStyle=fill;g.fill()};
  g.shadowColor="#21136d66";g.shadowBlur=55;g.shadowOffsetY=28;
  box(-157,-90,338,221,19,"#b6affc");
  box(-164,-102,338,221,19,"#d2cffe");
  box(-171,-114,338,221,19,"#fbfbff");g.shadowColor="transparent";
  g.fillStyle="#dcd9f8";for(let y=-91;y<95;y+=12)for(let x=-145;x<160;x+=12)g.fillRect(x,y,1.45,1.45);
  g.lineWidth=2.2;g.strokeStyle="#786ee4";g.lineCap="round";
  for(const x of [-1,1])for(const y of [-1,1]){
    g.beginPath();g.moveTo(x*122,y*77-3);g.lineTo(x*142,y*77-3);g.lineTo(x*142,y*57-3);g.stroke();
  }
  g.save();g.translate(-139,-75);g.scale(.87,.86);g.strokeStyle="#211858";inkPath(g,5,1);g.restore();
  const grad=g.createLinearGradient(-40,0,49,0);grad.addColorStop(0,"#9589f700");grad.addColorStop(1,"#9589f757");
  box(-40,-100,89,193,2,grad);box(48,-101,2.5,194,1,"#7761ef");g.restore();
  g.beginPath();g.arc(417,300,41,0,7);g.fillStyle="#4ce6bf";g.shadowColor="#160a6644";g.shadowBlur=20;g.fill();g.shadowColor="transparent";
  g.strokeStyle="#1d3052";g.lineWidth=5;g.lineJoin="round";g.lineCap="round";g.beginPath();g.moveTo(399,301);g.lineTo(412,313);g.lineTo(436,287);g.stroke();
}
async function sampleFile(id,v,forged=false){
  const canvas=document.createElement("canvas");canvas.width=680;canvas.height=350;
  const g=canvas.getContext("2d");g.fillStyle="white";g.fillRect(0,0,680,350);
  g.scale(2,2);g.translate(7,8+Math.sin(v)*5);g.rotate(Math.cos(v)*.02);g.strokeStyle="#182554";
  inkPath(g,id,v,forged);
  const blob=await new Promise(ok=>canvas.toBlob(ok,"image/png"));
  return new File([blob],"practice_"+id+"_"+v+".png",{type:"image/png"});
}
async function samples(){
  const out=[];
  for(let id=1;id<=10;id++)for(let v=1;v<=11;v++)out.push({id:"Sample "+id,type:v>7?"forg":"org",file:await sampleFile(id,v,v>7)});
  return out;
}
// A passphrase unlocks only this browser's private workspace. No server authentication.
let active=null,profile=null,mode="sign",current="",trainingJob=null,jobSerial=0,query=null,previewURL="",manifest=null;
const enc=new TextEncoder(),dec=new TextDecoder();
const randomBytes=n=>crypto.getRandomValues(new Uint8Array(n));
async function keyFor(password,salt){
  const root=await crypto.subtle.importKey("raw",enc.encode(password),"PBKDF2",false,["deriveKey"]);
  return crypto.subtle.deriveKey({name:"PBKDF2",salt,iterations:600000,hash:"SHA-256"},root,
      {name:"AES-GCM",length:256},false,["encrypt","decrypt"]);
}
async function seal(key,value){
  const iv=randomBytes(12);
  return {iv,bytes:await crypto.subtle.encrypt({name:"AES-GCM",iv},key,enc.encode(JSON.stringify(value)))};
}
async function unseal(key,record){
  return JSON.parse(dec.decode(await crypto.subtle.decrypt({name:"AES-GCM",iv:record.iv},key,record.bytes)));
}
// A login connection can close while the training worker is still busy.
// Keep each connection only for one operation, including the commit.
function openVault(){
  return new Promise((ok,no)=>{
    const req=indexedDB.open("signguard.local.1",1);
    let blocked=false;
    req.onblocked=()=>{
      blocked=true;
      no(Error("Close other SignGuard tabs and try again."));
    };
    req.onupgradeneeded=()=>{
      if(blocked){req.transaction.abort();return}
      if(!req.result.objectStoreNames.contains("vault"))req.result.createObjectStore("vault");
    };
    req.onerror=()=>no(req.error);
    req.onsuccess=()=>{
      const connection=req.result;
      if(blocked){connection.close();return}
      connection.onversionchange=()=>connection.close();
      ok(connection);
    };
  });
}
function vaultTransaction(connection,action,id,value,owner){
  return new Promise((ok,no)=>{
    const tx=connection.transaction("vault",action==="get"?"readonly":"readwrite");
    const vault=tx.objectStore("vault");
    let op,reason;
    tx.oncomplete=()=>ok(op.result);
    tx.onabort=()=>no(reason||tx.error||new DOMException("Storage transaction aborted.","AbortError"));
    if(!owner){
      op=action==="get"?vault.get(id):vault[action](value,id);
      return;
    }
    // Never write an orphaned model or replace another profile after site data was reset.
    const check=vault.get(owner.name);
    check.onsuccess=()=>{
      try{
        const salt=check.result?.salt;
        if(active!==owner||!salt||salt.length!==owner.salt.length||!owner.salt.every((v,i)=>v===salt[i])){
          throw Error("The local profile changed or was removed. Export a backup before signing in again.");
        }
        op=vault.put(value,id);
      }catch(err){reason=err;tx.abort()}
    };
  });
}
async function store(action,id,value,owner){
  for(let attempt=0;attempt<2;attempt++){
    let connection;
    try{
      connection=await openVault();
      return await vaultTransaction(connection,action,id,value,owner);
    }catch(err){
      if(attempt>0||!["InvalidStateError","AbortError","UnknownError"].includes(err?.name))throw err;
    }finally{connection?.close()}
  }
}
async function savePart(part,data){
  const user=active;
  if(!user.demo){
    const packed=await seal(user.key,data);
    if(active!==user)return;
    await store("put",user.name+":"+part,packed,user);
  }
  if(active===user)profile[part]=data;
}
function authMode(which){
  mode=which;const joining=mode==="join";
  $("sign").setAttribute("aria-pressed",!joining);$("join").setAttribute("aria-pressed",joining);
  $("formtitle").textContent=joining?"Create your profile":"Welcome back";
  $("formintro").textContent=joining?"Use a unique password. Profiles stay in this browser and cannot be recovered.":"Sign in to your workspace on this browser.";
  $("password").autocomplete=joining?"new-password":"current-password";
  $("password").placeholder=joining?"At least 8 characters":"Enter password";
  $("submitAuth").querySelector("span").textContent=joining?"Create profile":"Sign in";
  $("authMessage").textContent="";
}
async function access(event){
  event.preventDefault();
  const name=$("username").value.trim().toLowerCase(),pass=$("password").value,creating=mode==="join";
  const msg=$("authMessage");msg.textContent="";
  if(!/^[a-z0-9_.-]{3,36}$/.test(name)){msg.textContent="Use 3–36 letters, numbers, dots, hyphens or underscores.";return}
  if(!globalThis.crypto?.subtle){msg.textContent="Open on HTTPS or localhost to create a profile.";return}
  const controls=["sign","join","demo","submitAuth"];for(const id of controls)$(id).disabled=true;
  try{
    const known=await store("get",name);
    if(creating&&known){msg.textContent="This profile exists. Choose Sign in.";return}
    if(!creating&&!known){msg.textContent="No profile here yet. Choose Create profile.";return}
    const salt=known?.salt||randomBytes(16),key=await keyFor(pass,salt);
    if(creating)await store("add",name,{salt,...await seal(key,{name})});
    else{try{await unseal(key,known)}catch{msg.textContent="Incorrect password for this local profile.";return}}
    const saved={model:null,history:[]};
    for(const part of ["model","history"]){
      const row=await store("get",name+":"+part);
      if(row)saved[part]=await unseal(key,row);
    }
    enter({name,key,salt,demo:false},saved);
  }catch(err){msg.textContent="Could not open browser storage. Enable site data and try again. "+err.message}
  finally{for(const id of controls)$(id).disabled=false}
}
const pages=[["verify","Verify signature","Verify"],["folder","Dataset & training","Dataset"],["history","History","History"],["metrics","Performance","Results"],["grid","Confusion matrix","Matrix"]];
const button=(id,text,ico="",kind="")=>'<button type="button" id="'+id+'" class="'+kind+'">'+(ico?icon(ico):"")+text+"</button>";
const title=(name,sub)=>'<div class="title"><h1>'+name+'</h1><p>'+sub+"</p></div>";
const stats=items=>'<div class="stats">'+items.map(([k,v])=>'<div class="stat"><small>'+k+'</small><b>'+v+'</b></div>').join("")+"</div>";
const help=(i,head,text)=>'<div class="help">'+icon(i)+'<div><strong>'+head+'</strong><p>'+text+"</p></div></div>";
const table=(heads,rows)=>'<div class="scroll"><table><thead><tr>'+heads.map(h=>"<th>"+h+"</th>").join("")+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join("")+"</tr>").join("")+"</tbody></table></div>";
const on=(id,handler)=>$(id).onclick=handler;
function enter(user,data){
  active=user;profile=data;
  if(!user.demo)try{localStorage.setItem("sg-profile-seen","yes")}catch{}
  $("entry").hidden=true;$("workspace").hidden=false;$("access").reset();$("password").type="password";
  $("ident").textContent=user.name;$("role").textContent=user.demo?"Temporary session":"Browser profile";
  $("avatar").textContent=user.name.slice(0,2).toUpperCase();
  $("nav").innerHTML=pages.map(([id,name,short])=>'<button data-page="'+id+'">'+icon(id)+'<span class="full">'+name+'</span><span class="short">'+short+'</span></button>').join("");
  for(const b of $("nav").children)b.onclick=()=>go(b.dataset.page);
  go(data.model?"verify":"folder");
}
function clearPreview(){
  if(previewURL)URL.revokeObjectURL(previewURL);
  previewURL="";query=null;
}
function quit(){
  if(trainingJob)return;
  active=null;profile=null;manifest=null;clearPreview();
  $("page").replaceChildren();$("notice").replaceChildren();$("workspace").hidden=true;$("entry").hidden=false;
  authMode("sign");window.scrollTo(0,0);
}
function go(id){
  if(trainingJob)return;
  clearPreview();manifest=null;current=id;note("");
  $("mode").textContent=active.demo?"Sample workspace · not saved":active.name+" · stored in this browser";
  for(const b of $("nav").children){if(b.dataset.page===id)b.setAttribute("aria-current","page");else b.removeAttribute("aria-current")}
  if(id==="folder")folderPage();
  else if(id==="history")historyPage();
  else if(!profile.model){
    $("page").innerHTML=title(pages.find(x=>x[0]===id)[1],"This workspace has no trained model yet.")+
      '<div class="panel"><h2>Set up your dataset</h2><p>Train on your own folder or restore a private model backup.</p><div class="actions">'+button("start","Go to dataset","folder","primary")+"</div></div>";
    on("start",()=>go("folder"));
  }else if(id==="verify")verifyPage();
  else if(id==="metrics")metricsPage();else matrixPage();
  window.scrollTo(0,0);
}
function folderPage(){
  const m=profile.model;
  $("page").innerHTML=title("Dataset & training","Choose the parent folder containing both image sets. Files are processed entirely on this device.")+
    (m?stats([["Enrolled writers",m.stats.writers],["Genuine images",m.stats.org],["Forged images",m.stats.forg],["Reference samples",m.stats.references]]):"")+
    '<div class="grid"><div class="panel"><h2>'+(m?"Replace training data":"Choose training data")+'</h2>'+
    '<div class="drop"><div class="glyph">'+icon("folder")+'</div><b id="folderName">Signature dataset</b><small>PNG, JPG, BMP or WebP · extracted folders only</small>'+
    '<input id="files" type="file" webkitdirectory multiple hidden>'+button("pick","Choose dataset folder","folder","primary")+'</div>'+
    '<div id="selection" hidden><label for="naming">Which part identifies the writer?</label><select id="naming"><option value="first">First number · original_12_3 → 12</option><option value="last">Last number · original_12_3 → 3</option><option value="folder">Writer subfolder inside each set</option></select><div id="summary"></div></div>'+
    '<div id="job" role="status" hidden><p id="jobText"></p><progress id="progress" max="100" value="0"></progress><div class="actions">'+button("stop","Cancel training")+'</div></div>'+
    '<div id="dataAlert" role="alert"></div></div>'+
    '<div class="panel"><h2>Folder layout</h2><pre>signatures/&#10;├── full_org/&#10;│   ├── original_1_1.png&#10;│   └── original_1_2.png&#10;└── full_forg/&#10;    ├── forgeries_1_1.png&#10;    └── forgeries_1_2.png</pre>'+
    help("user","Match writer IDs","The same ID must refer to the same person in both folders. Use at least 6 writers with 4 genuine and 2 forged images each.")+
    help("lock","Local processing","Only selected images are read. Keep the original dataset out of public repositories.")+
    '<details><summary>How this model works</summary><p>Images are cropped, normalized and compared using HOG gradients, local binary patterns, geometry and stroke distributions. A random forest, MLP, linear SVM and boosted decision stumps vote on pairs. This browser edition trains from scratch without the Colab CNN or Python files.</p></details></div></div>'+
    '<section class="panel"><h2>Private model backup</h2><p>Move a trained model and reference features between browsers. History is excluded. Store your encrypted backup privately.</p>'+
    '<div class="actions">'+(m&&!active.demo?button("exportModel","Export model","download"):"")+(!active.demo?button("importModel","Import model","upload"):"<small>Create a profile to use backups.</small>")+
    '<input id="backup" hidden type="file" accept=".sgmodel"></div><div id="backupArea"></div></section>';
  on("pick",()=>$("files").click());
  $("files").onchange=()=>{if($("files").files.length)reviewFiles()};
  $("naming").onchange=reviewFiles;
  on("stop",stopJob);
  if(!active.demo){
    if(m)on("exportModel",()=>backupForm(false));
    on("importModel",()=>$("backup").click());
    $("backup").onchange=()=>{if($("backup").files.length)backupForm(true)};
  }else{
    $("pick").disabled=true;$("pick").textContent="Sample files only";
    $("folderName").textContent="Practice dataset";
    $("pick").previousElementSibling.previousElementSibling.textContent="10 synthetic writers · no personal images";
    $("dataAlert").innerHTML='<p>Sign out and create a profile to train on your own files.</p>';
  }
}
function reviewFiles(){
  manifest=ML.parse($("files").files,$("naming").value);
  const {rows,counts,unknown,rejected}=manifest;
  const ok=counts.filter(w=>w.org>=4&&w.forg>=2),org=rows.filter(r=>r.type==="org").length;
  $("selection").hidden=false;$("dataAlert").innerHTML="";
  $("folderName").textContent=$("files").files[0].webkitRelativePath.split("/")[0];
  $("summary").innerHTML='<div class="info">'+org+" genuine · "+(rows.length-org)+" forged · "+ok.length+" eligible writers</div>"+
    (!rows.length?'<div class="warning">Select the extracted parent of full_org and full_forg. Check the writer ID rule above.</div>':"")+
    (unknown.length||rejected?'<p class="warning">'+unknown.length+' unrecognized names, '+rejected+' unsupported images. '+escapeHTML(unknown.slice(0,2).join(", "))+" will be skipped.</p>":"")+
    (counts.length>ok.length?'<p class="warning">'+(counts.length-ok.length)+' writers have too few samples and will be excluded.</p>':"")+
    (rows.length?'<details open><summary>Check writer IDs before training</summary>'+table(["Image","Writer"],[...rows.filter(r=>r.type==="org").slice(0,2),...rows.filter(r=>r.type==="forg").slice(0,2)].map(r=>[escapeHTML(r.file.name),escapeHTML(r.id)]))+
    '<details><summary>All writer counts</summary>'+table(["Writer","Genuine","Forged"],counts.map(w=>[escapeHTML(w.id),w.org,w.forg]))+'</details></details>':"")+
    '<div class="actions">'+button("train","Train model","flask","primary")+"</div>";
  $("train").disabled=ok.length<6;
  on("train",async()=>{
    if(profile.model&&!await ask("Replace model?","The current model will be replaced after training succeeds. Previous reports stay in history.","Train and replace"))return;
    startJob(manifest.rows);
  });
}
function lockJob(locked){
  for(const b of [...$("nav").children,$("exit"),$("pick"),$("naming"),$("train"),$("exportModel"),$("importModel"),$("backupGo")])if(b)b.disabled=locked;
  $("job").hidden=!locked;
}
function stopJob(){
  jobSerial++;trainingJob?.terminate?.();trainingJob=null;
  if(active.demo){quit();return}
  lockJob(false);$("dataAlert").innerHTML='<div class="info">Training cancelled. No changes saved.</div>';
}
async function startJob(rows){
  const serial=++jobSerial;
  trainingJob={};lockJob(true);$("stop").disabled=false;$("dataAlert").innerHTML="";
  const update=(msg,val)=>{if(jobSerial===serial){$("jobText").textContent=msg+" · "+val+"%";$("progress").value=val}};
  update("Opening images",0);
  function failure(message){
    if(serial!==jobSerial)return;
    trainingJob?.terminate?.();trainingJob=null;lockJob(false);
    $("dataAlert").innerHTML='<div class="error">'+escapeHTML(message)+'</div>';
  }
  async function done(model){
    if(serial!==jobSerial)return;
    trainingJob?.terminate?.();$("stop").disabled=true;
    trainingJob={};
    model.created=Date.now();
    const warn=event=>{event.preventDefault();event.returnValue=true};
    if(!active.demo)window.addEventListener("beforeunload",warn);
    async function saveTrainedModel(){
      if(serial!==jobSerial)return;
      $("dataAlert").replaceChildren();$("backupArea").replaceChildren();
      $("job").hidden=false;update("Saving trained model",100);
      try{await savePart("model",model)}
      catch(e){
        $("job").hidden=true;
        const detail=e?.name==="QuotaExceededError"?"Free some disk space without clearing site data.":e?.message||"Browser storage is unavailable.";
        $("dataAlert").innerHTML='<div class="error">Training finished, but the model was not saved. '+escapeHTML(detail)+'</div>'+
          '<p>Keep this tab open. Retry saving or export the new model as a password-protected backup.</p>'+
          '<div class="actions">'+button("retrySave","Retry save","","primary")+button("rescueModel","Export backup","download")+button("discardPending","Discard unsaved model","","danger")+'</div>';
        on("retrySave",saveTrainedModel);
        on("rescueModel",()=>{backupForm(false,model);$("phrase").focus()});
        on("discardPending",async()=>{
          if(!await ask("Discard unsaved model?","This will discard the newly trained model from this tab. Previously saved data will stay unchanged.","Discard"))return;
          window.removeEventListener("beforeunload",warn);
          $("backupArea").replaceChildren();trainingJob=null;lockJob(false);
          $("dataAlert").innerHTML='<div class="info">Unsaved model discarded.</div>';
        });
        return;
      }
      window.removeEventListener("beforeunload",warn);
      trainingJob=null;lockJob(false);go("verify");
      if(!active.demo)note("Training complete. "+model.stats.writers+" writers enrolled. Review test results in Performance.","success");
    }
    await saveTrainedModel();
  }
  try{
    if(typeof Worker==="undefined"||typeof OffscreenCanvas==="undefined"){
      const trained=await ML.train(rows,(msg,v)=>{if(serial!==jobSerial)throw Error("Cancelled");update(msg,v)});
      await done(trained);return;
    }
    const source=engine.toString()+'\nself.onmessage=async function(e){try{const model=await engine().train(e.data,(text,val)=>self.postMessage({text,val}));self.postMessage({model})}catch(err){self.postMessage({error:err.message})}}';
    const url=URL.createObjectURL(new Blob([source],{type:"text/javascript"}));
    const worker=new Worker(url);trainingJob=worker;URL.revokeObjectURL(url);
    worker.onmessage=({data})=>{if(data.error)failure(data.error);else if(data.model)done(data.model);else update(data.text,data.val)};
    worker.onerror=e=>failure(e.message||"The training worker could not run. Use a current desktop browser.");
    worker.postMessage(rows);
  }catch(e){failure(e.message)}
}
function backupForm(read,modelToExport=profile.model){
  const file=$("backup").files[0];
  $("backupArea").innerHTML='<label for="phrase">'+(read?"Backup password":"Choose a backup password")+'</label><div class="actions"><input id="phrase" type="password" autocomplete="new-password" placeholder="At least 8 characters" maxlength="128">'+button("backupGo",read?"Unlock and import":"Save backup","","primary")+'</div><p id="backupNote" role="status"></p>';
  on("backupGo",async()=>{
    const pass=$("phrase").value,user=active;
    if(pass.length<8){$("backupNote").textContent="Use at least 8 characters.";return}
    if(read&&profile.model&&!await ask("Replace model?","Restore this backup in place of your current trained model?","Replace"))return;
    $("backupGo").disabled=true;
    try{
      if(read){
        if(file.size>150*1024*1024)throw Error("Backup exceeds 150 MB.");
        const bytes=new Uint8Array(await file.arrayBuffer());
        if(dec.decode(bytes.slice(0,4))!=="SG01")throw Error("Select a SignGuard .sgmodel file.");
        const key=await keyFor(pass,bytes.slice(4,20));
        const data=await unseal(key,{iv:bytes.slice(20,32),bytes:bytes.slice(32)});
        if(data.version!==1||!data.fit||!data.gallery?.length||!data.stats||data.pair?.length!==5)throw Error("Invalid backup.");
        if(active!==user||trainingJob)return;
        await savePart("model",data);
        if(active===user){go("verify");note("Model restored from backup.","success")}
      }else{
        const salt=randomBytes(16),key=await keyFor(pass,salt);
        if(active!==user)return;
        const sealed=await seal(key,modelToExport);
        download(new Blob(["SG01",salt,sealed.iv,sealed.bytes]),"SignGuard.sgmodel");
        if($("backupArea"))$("backupArea").innerHTML='<p>Keep the backup and password safe. You need both to restore the model.</p>';
      }
    }catch(e){if($("backupNote"))$("backupNote").textContent=e.name==="OperationError"?"Wrong password or damaged backup.":e.message}
    finally{if($("backupGo"))$("backupGo").disabled=false}
  });
}
function verifyPage(){
  const m=profile.model;
  $("page").innerHTML=title("Verify a signature","Check one image against all "+m.stats.writers+" enrolled writers.")+
    (active.demo?'<div class="info">Practice mode uses synthetic strokes. These results do not measure accuracy on real signatures.</div>':"")+
    (m.reviewOnly?'<div class="warning">Manual review only. No tested threshold produced a correct identification while keeping both validation error rates within 5%. All decisions are uncertain. Check the writer labels and use more varied samples.</div>':"")+
    (!active.demo&&(m.stats.correct<.7||m.search.values[4]>.1||m.stats.wrong>0)?'<div class="warning">Check the test results before relying on a match. The correct writer was accepted on '+pct(m.stats.correct)+' of genuine probes. Wrong-identity accepts totaled '+m.stats.wrong+'. Use independent review.</div>':"")+
    '<div class="grid"><section class="panel"><h2>Questioned signature</h2>'+
    '<div class="drop" id="drop"><div class="glyph" id="glyph">'+icon("upload")+'</div><img id="preview" alt="Selected signature" hidden><b id="fileName">Drop an image here</b><small>PNG, JPG, BMP or WebP · up to 16 MB</small>'+
    '<input type="file" id="image" accept=".png,.jpg,.jpeg,.webp,.bmp" hidden>'+button("browse","Browse files","folder")+'</div>'+
    (active.demo?'<div class="actions">'+button("practiceA","Try original")+button("practiceB","Try imitation")+"</div>":"")+
    '<div class="actions">'+button("check","Verify signature","verify","primary wide")+'</div><p id="checkMessage" role="alert"></p></section>'+
    '<section class="panel" id="out"><h2>Verification result</h2>'+
    help("folder","Search the gallery","The model compares your image with "+m.stats.references+" stored reference samples.")+
    help("verify","Review the decision","Close scores go to manual review. A weak match may also mean the writer is missing from the gallery.")+
    help("lock","Keep images private","Only results and filenames go into your local history.")+'</section></div><div id="detail"></div>';
  $("check").disabled=true;
  on("browse",()=>$("image").click());
  $("image").onchange=()=>selectImage($("image").files[0]);
  const drop=$("drop");
  drop.ondragover=e=>{e.preventDefault();drop.classList.add("over")};drop.ondragleave=()=>drop.classList.remove("over");
  drop.ondrop=e=>{e.preventDefault();drop.classList.remove("over");selectImage(e.dataTransfer.files[0])};
  if(active.demo){on("practiceA",async()=>selectImage(await sampleFile(5,22)));on("practiceB",async()=>selectImage(await sampleFile(5,23,true)))}
  on("check",verify);
}
function selectImage(file){
  if(!file||current!=="verify"||!active)return;
  if($("detail").innerHTML)go("verify");
  clearPreview();$("check").disabled=true;$("preview").hidden=true;$("glyph").hidden=false;
  $("fileName").textContent="Drop an image here";
  if(!/\.(png|jpe?g|bmp|webp)$/i.test(file.name)||file.size>16*1024*1024){$("checkMessage").textContent="Choose a supported signature image up to 16 MB.";return}
  query=file;previewURL=URL.createObjectURL(file);$("preview").src=previewURL;$("preview").hidden=false;
  $("glyph").hidden=true;$("fileName").textContent=file.name;$("checkMessage").textContent="";$("check").disabled=false;
}
const flag=d=>'<span class="flag '+(d==="Genuine"?"success":d==="Uncertain"?"warning":"error")+'">'+escapeHTML(d)+'</span>';
function bars(keys,scores){
  return keys.map((key,i)=>'<div class="measure"><div class="spread"><span>'+key+'</span><strong>'+pct(scores[i])+'</strong></div><div class="meter"><div style="width:'+pct(scores[i])+'"></div></div></div>').join("");
}
async function verify(){
  const file=query,m=profile.model,user=active;
  if(!file)return;
  $("check").disabled=true;$("checkMessage").textContent="Comparing references…";
  try{
    const f=await ML.extract(file);
    if(query!==file||active!==user)return;
    const r=ML.rank(m,f);
    const row={...r,decision:ML.decide(m,r),date:Date.now(),file:file.name,threshold:m.reviewOnly?null:m.threshold,margin:m.margin,refs:m.stats.references,demo:user.demo,trained:m.created};
    if(![row.score,row.gap,...row.scores,...row.features].every(Number.isFinite))throw Error("Model scores are invalid. Train the model again.");
    $("out").innerHTML='<div class="spread"><h2>Verification result</h2>'+flag(row.decision)+'</div>'+
      '<div class="score"><div class="ring" style="--fill:'+pct(row.score)+'"><b>'+pct(row.score)+'</b></div><div><small>Best candidate</small><h2>'+escapeHTML(row.id)+'</h2><p>Ensemble match score</p></div></div>'+
      '<div class="spread"><span>Acceptance threshold</span><b>'+(m.reviewOnly?'Review only':pct(m.threshold))+'</b></div><hr><div class="spread"><span>Runner-up gap</span><b>'+gapText(row.gap)+'</b></div>'+
      '<p>'+(row.decision==="Genuine"?"High model score. Check the source independently.":row.decision==="Uncertain"?"Borderline score or similar candidates. Review manually.":"Weak match. The writer may be absent from the gallery.")+'</p><div class="actions">'+button("pdf","Download PDF report","download","primary wide")+"</div>";
    $("detail").innerHTML='<div class="grid"><section class="panel"><h2>Model scores</h2><p>Mean of the two highest-ranked references.</p>'+bars(ML.names,row.scores)+'</section><section class="panel"><h2>Feature similarity</h2><p>Compared with the closest individual reference.</p>'+bars(labels,row.features)+'</section></div><p class="small">Scores are uncalibrated. This academic tool cannot establish authorship or detect a copied genuine image.</p>';
    on("pdf",()=>pdfReport(row));$("checkMessage").textContent="";
    try{await savePart("history",[row,...profile.history].slice(0,500))}catch{note("Unable to save history. Download your PDF before leaving.","warning")}
  }catch(e){if(file===query)$("checkMessage").textContent=e.message||"Choose a valid image."}
  finally{if(query===file)$("check").disabled=false}
}
function historyPage(){
  const rows=profile.history;
  $("page").innerHTML=title("Verification history","The latest 500 checks in this profile. Images are never saved in history.")+
    '<section class="panel">'+(!rows.length?'<h2>No checks yet</h2><p>Verify a signature to create your first report.</p><div class="actions">'+button("firstCheck","Verify signature","verify","primary")+'</div>':
    '<div class="spread"><h2>'+rows.length+' saved '+(rows.length===1?"check":"checks")+'</h2><div class="spread">'+button("csv","Export CSV","download")+button("clearHistory","Clear history","","danger")+'</div></div>'+
    table(["Date","File","Candidate","Result","Score","Report"],rows.map((r,i)=>[dateText(r.date),escapeHTML(r.file),escapeHTML(r.id),flag(r.decision),pct(r.score),button("pdf"+i,"PDF","download")])))+"</section>";
  if(!rows.length){on("firstCheck",()=>go("verify"));return}
  rows.forEach((r,i)=>on("pdf"+i,()=>pdfReport(r)));
  on("csv",()=>{
    const quote=v=>'"'+String(v).replace(/^[\s]*[=+@\-\t\r]/,"'$&").replaceAll('"','""')+'"';
    const csv=[["Time (UTC)","File","Candidate","Decision","Score (%)","Threshold (%)","Runner-up gap (pp)","Model date","Practice"],
      ...rows.map(r=>[new Date(r.date).toISOString(),r.file,r.id,r.decision,(r.score*100).toFixed(3),r.threshold==null?"Review":(r.threshold*100).toFixed(3),(r.gap*100).toFixed(3),new Date(r.trained).toISOString(),r.demo])]
      .map(row=>row.map(quote).join(",")).join("\r\n");
    download(new Blob(["\ufeff",csv],{type:"text/csv;charset=utf-8"}),"SignGuard-history.csv");
  });
  on("clearHistory",async()=>{
    if(await ask("Clear verification history?","All reports for this profile will be deleted. Your model will remain available.","Delete history")){
      try{await savePart("history",[]);go("history")}catch(e){note(e.message)}
    }
  });
}
function demoWarning(){
  return active.demo?'<div class="warning">Synthetic practice data only. These metrics are not evidence of real-world performance.</div>':"";
}
function metricsPage(){
  const m=profile.model,s=m.stats;
  $("page").innerHTML=title("Model performance","Test results for the model trained on "+dateText(m.created)+".")+demoWarning()+
    stats([["Training pairs",s.pairs],["Test pairs",s.testPairs],["Validation threshold",m.reviewOnly?"Review":pct(m.threshold)],["Test searches",s.probes]])+
    '<section class="panel panelblock"><h2>Pair classification</h2><p>Genuine pairs are positive. Non-matches include forgeries and other writers. Decision cutoff is 50%.</p>'+
    table(["Classifier","Accuracy","Precision","Recall","F1","FAR","FRR"],m.pair.map((r,i)=>[ML.names[i],...r.values.map(pct)]))+
    '<p class="small">FAR measures false acceptance. FRR measures false rejection. A dash means the denominator is zero.</p></section>'+
    '<section class="panel panelblock"><div class="spread"><h2>One-image gallery search</h2>'+button("openMatrix","Confusion matrix","grid")+'</div>'+
    '<p>Each held-out signature is compared with the full reference gallery. Uncertain results count as rejected.</p>'+
    table(["Accuracy","Precision","Recall","F1","FAR","FRR"],[m.search.values.map(pct)])+
    '<p>Correct writer accepted on '+pct(s.correct)+' of genuine probes. '+s.wrong+' wrong-identity accepts and '+s.uncertain+' uncertain decisions. The binary matrix counts an acceptance under any ID as accepted.</p></section>'+
    '<section class="panel panelblock"><h2>Training details</h2><p>'+s.train+' writers for fitting, '+s.val+' for threshold calibration and '+s.test+' for held-out testing. Writer groups are disjoint. Each enrolled writer supplies 2–4 references, excluded from search probes. Up to 30 probes per label per test writer are used.</p>'+
    '<p>48 randomized trees, a 16-neuron MLP, a linear SVM with a sigmoid score and logistic gradient boosting with up to 72 stumps. The ensemble averages all four scores. Validation selects a score threshold and runner-up gap targeting at most 5% wrong-writer accepts on genuine probes and 5% false accepts on forgeries. These limits are not guaranteed on test data. Gaps below '+gapText(m.margin)+' or scores just below threshold are flagged for review.</p>'+
    '<p>'+s.failed+' unusable files and '+s.duplicates+' duplicates skipped. '+s.excluded+' writers with usable images had too few examples. Unknown writers were not separately tested. Small writer groups can make estimates unstable.</p></section>';
  $("page").querySelector("tbody tr:last-child").className="focus";on("openMatrix",()=>go("grid"));
}
function matrixPage(){
  const m=profile.model;
  $("page").innerHTML=title("Confusion matrix","Rows show the actual class. Columns show the predicted class.")+demoWarning()+
    '<div class="grid"><section class="panel"><label for="which" style="margin-top:0">Evaluation</label><select id="which">'+[...ML.names.map(x=>"Pair · "+x),"Full gallery search"].map((n,i)=>'<option value="'+i+'">'+n+'</option>').join("")+'</select><div id="heat"></div></section><section id="key" class="panel"></section></div>';
  $("which").value="5";
  function show(){
    const idx=Number($("which").value),search=idx===5,r=search?m.search:m.pair[idx];
    const neg=search?"Rejected":"Non-match",pos=search?"Accepted":"Match",mx=Math.max(1,...r.cm);
    let html='<div class="matrix"><span>Actual ↓</span><strong>'+neg+'</strong><strong>'+pos+'</strong>';
    for(let i=0;i<4;i++){
      if(i===0)html+='<strong>'+(search?"Forged":"Non-match")+'</strong>';
      if(i===2)html+='<strong>Genuine</strong>';
      const a=Math.round(10+52*r.cm[i]/mx);
      html+='<div class="cell" style="background:color-mix(in srgb,var(--plot) '+a+'%,var(--sheet));color:'+(a>42?"white":"var(--ink)")+'"><strong>'+r.cm[i]+'</strong><span>'+["TN","FP","FN","TP"][i]+"</span></div>";
    }
    $("heat").innerHTML=html+'</div><p>'+(search?"Uncertain decisions are included in the rejected column.":"Pair scores of 50% or more predict a genuine match.")+'</p>';
    $("key").innerHTML='<h2>Reading the results</h2>'+stats([["Accuracy",pct(r.values[0])],["F1 score",pct(r.values[3])]])+
      ["Correctly rejected negatives","Incorrectly accepted negatives","Genuine samples rejected","Genuine samples accepted"].map((v,i)=>'<div class="measure spread"><span>'+v+'</span><strong>'+r.cm[i]+'</strong></div>').join("")+
      (search?'<p>Wrong writer accepted on '+m.stats.wrong+' genuine probes. Check Performance for identification results.</p>':"");
  }
  $("which").onchange=show;show();
}
// Dependency-free PDF with a high-resolution page. Canvas text supports Unicode filenames.
function pdfReport(row){
  const c=document.createElement("canvas");c.width=1240;c.height=1754;
  const g=c.getContext("2d");g.scale(2,2);
  const ink="#20223c",gray="#555d78",purple="#5341c9";
  function box(x,y,w,h,color){g.fillStyle=color;g.fillRect(x,y,w,h)}
  function text(v,x,y,size=12,color=ink,bold=false,width=525){
    g.font=(bold?"bold ":"")+size+"px Arial, sans-serif";g.fillStyle=color;
    let s=String(v).replace(/[\x00-\x1f]/g," ");if(s.length>85)s=s.slice(0,82)+"…";
    g.fillText(s,x,y,width);
  }
  box(0,0,620,877,"white");box(0,0,620,100,"#28216e");
  text("SignGuard AI",40,43,25,"white",true);text("Signature verification report",40,72,15,"#ddd9ff");
  text(row.demo?"PRACTICE DATA ONLY":"ACADEMIC USE",431,48,11,"white",true,148);
  text(row.decision,40,150,23,ink,true);text(pct(row.score),451,150,25,purple,true);
  text("Best candidate · "+row.id,40,177,13,gray,false,370);text("Match score",451,177,12,gray);
  box(40,201,540,1,"#d9d9e9");
  const lines=[["Input file",row.file],["Reviewed",dateText(row.date)],["Model trained",dateText(row.trained)],["Enrolled references",row.refs],["Acceptance threshold",pct(row.threshold)],["Runner-up gap",gapText(row.gap)+"  (minimum "+gapText(row.margin)+")"]];
  lines.forEach(([k,v],i)=>{text(k,40,230+23*i,12,gray);text(v,224,230+23*i,12,ink,true,350)});
  function group(title,y,keys,scores){
    text(title,40,y,16,purple,true);
    keys.forEach((k,i)=>{const v=Math.min(1,Math.max(0,scores[i])),h=y+27+i*24;text(k,40,h);box(229,h-8,264,6,"#eeedf7");box(229,h-8,v*264,6,purple);text(pct(v),524,h,12,ink,true)});
  }
  group("Individual scores and ensemble",395,ML.names,row.scores);
  group("Top reference feature similarities",562,labels,row.features);
  box(40,725,540,1,"#d9d9e9");text("Interpretation",40,754,14,ink,true);
  text("Scores do not prove authorship. A no-match can mean an unenrolled writer.",40,778,12,gray);
  text("A copied image can score highly. Confirm all consequential decisions independently.",40,798,12,gray);
  text("Browser model  /  HOG, LBP and shape features  /  Four-classifier soft vote",40,839,11,purple);
  const jpg=Uint8Array.from(atob(c.toDataURL("image/jpeg",.94).split(",")[1]),v=>v.charCodeAt(0));
  let len=0;const pieces=[],offsets=[0];
  function push(s){const bytes=typeof s==="string"?enc.encode(s):s;pieces.push(bytes);len+=bytes.length}
  function obj(id,body){offsets[id]=len;push(id+" 0 obj\n"+body+"\nendobj\n")}
  push("%PDF-1.4\n");obj(1,"<< /Type /Catalog /Pages 2 0 R >>");obj(2,"<< /Type /Pages /Count 1 /Kids [3 0 R] >>");
  obj(3,"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /XObject << /Im 4 0 R >> >> /Contents 5 0 R >>");
  offsets[4]=len;push("4 0 obj\n<< /Type /XObject /Subtype /Image /Width 1240 /Height 1754 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length "+jpg.length+" >>\nstream\n");
  push(jpg);push("\nendstream\nendobj\n");const op="q 595 0 0 842 0 0 cm /Im Do Q\n";
  obj(5,"<< /Length "+op.length+" >>\nstream\n"+op+"endstream");
  const xref=len;push("xref\n0 6\n0000000000 65535 f \n");for(const offset of offsets.slice(1))push(String(offset).padStart(10,"0")+" 00000 n \n");
  push("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n"+xref+"\n%%EOF\n");
  download(new Blob(pieces,{type:"application/pdf"}),"SignGuard-"+row.date+".pdf");
}
function setTheme(night){
  document.documentElement.dataset.theme=night?"night":"day";
  $("theme").innerHTML=icon(night?"sun":"moon");$("theme").title=night?"Use day mode":"Use night mode";
  $("theme").setAttribute("aria-label",$("theme").title);
  try{localStorage.setItem("sg-theme",night?"night":"day")}catch{}
}
function setup(){
  illustrate();
  let night=false;try{night=localStorage.getItem("sg-theme")==="night"}catch{}setTheme(night);
  on("theme",()=>setTheme(document.documentElement.dataset.theme!=="night"));
  on("sign",()=>authMode("sign"));on("join",()=>authMode("join"));on("exit",quit);
  on("reveal",()=>{const p=$("password");p.type=p.type==="text"?"password":"text";$("reveal").setAttribute("aria-label",p.type==="text"?"Hide password":"Show password")});
  $("access").onsubmit=access;
  on("demo",async()=>{
    $("demo").disabled=true;
    try{const rows=await samples();if(!active){enter({name:"Practice",demo:true},{model:null,history:[]});await startJob(rows)}}
    catch(err){if(active)quit();$("authMessage").textContent=err.message}
    finally{$("demo").disabled=false}
  });
  if(!globalThis.crypto?.subtle)$("authMessage").textContent="Use HTTPS or localhost for browser storage and training.";
  else if(!("webkitdirectory" in document.createElement("input")))$("authMessage").textContent="For folder training, open this site in current Chrome or Edge on a computer.";
  else{
    try{if(!localStorage.getItem("sg-profile-seen"))authMode("join")}catch{}
  }
}
if(typeof document!=="undefined")setup();
