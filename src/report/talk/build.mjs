// Run from the project root after compiling the numeric reference.
// Environment: RUNTIME_NODE_MODULES, RUNTIME_PYTHON, SKILL_DIR, PROJECT_PYTHON.
import fs from 'node:fs/promises';
import {createHash} from 'node:crypto';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
const here=path.dirname(fileURLToPath(import.meta.url));
const project=path.resolve(here,'../../..');
const tmp=path.join(project,'cache/second_review/talk');
const {RUNTIME_NODE_MODULES,SKILL_DIR,RUNTIME_PYTHON}=process.env;
const py=process.env.PROJECT_PYTHON||'python';
const imp=(...pp)=>import(pathToFileURL(path.join(...pp)).href);
const {Presentation,PresentationFile}=await imp(RUNTIME_NODE_MODULES,'@oai/artifact-tool/dist/artifact_tool.mjs');
const {makeSpeakerNotesParagraphs,finalizePresentation}=await imp(SKILL_DIR,'container_tools/artifact_tool_utils.mjs');
const {defineLayoutSlot,fillLayoutSlot}=await imp(SKILL_DIR,'container_tools/native_layout_slots.mjs');
await fs.mkdir(tmp,{recursive:true});
const ref=path.join(project,'deliverables/ieee/presentation/BME1323_Slide_Math.pdf');
const evidence=JSON.parse(await fs.readFile(path.join(tmp,'math_source.json'),'utf8'));
const data=await fs.readFile(path.join(project,'outputs/ieee/results.json'));
const sha=x=>createHash('sha256').update(x).digest('hex');
const tex=ref.replace(/\.pdf$/,'.tex');
if(sha(data)!==evidence.summary || sha(await fs.readFile(tex))!==evidence.tex ||
   (await fs.stat(ref)).mtimeMs < (await fs.stat(tex)).mtimeMs) {
 throw new Error('Rebuild the numeric reference PDF with the current data first.');
}
const {ddi,pad}=JSON.parse(data);
const models=['M1','M2','M3a','M3b','M4a','M4b'];
const dec=(x,n=3)=>x.toFixed(n).replace('-','−');
const pp=(x,n=1)=>(x>0?'+':'')+dec(x*100,n);
const aucs=m=>[ddi,pad].map(d=>d.models[m].auc.point);
const rates=m=>pad.groups.map(g=>pad.models[m].groups[g].point);
const fractions=m=>pad.groups.map(g=>{const x=pad.models[m].groups[g];return x.correct+'/'+x.n});
const labels=['Global color, logistic','Color and contrast, logistic','M2 features, random forest',
              'M2 features, kernel SVM','ResNet-50, logistic','ViT-B/16, logistic'];
const tnr='Times New Roman', cm='Cambria Math';
const fontPolicy={basis:'user_request',families:[tnr,cm],requestQuote:'纯英文全部使用TimesNewRoman，备注写中文，公式和数字都先用Latex编辑成PDF，写入ppt时先参考Latex再用Latin modern math或Cambria Math写入PPT'};
const navy='#102F4D',ink='#172F48',secondary='#405970',blue='#09539B',ocean='#0072B2',
   rust='#B94A08',gold='#FDE39C',teal='#007B63',pale='#EAF2F9',orangePale='#FDF0E5',
   white='#FFFFFF',rule='#B7CCD9';
const ppt=Presentation.create({slideSize:{width:1280,height:720}});
ppt.theme.defaultFont=tnr;
const clear={style:'solid',fill:'none',width:0};
const geo=(left,top,width,height)=>({left,top,width,height});
function style(pt,color=ink,bold=false,align='left',options={}) {
 return {typeface:tnr,fontSize:pt+'pt',bold,color,alignment:align,verticalAlignment:'middle',
         insets:0,wrap:'square',autoFit:'none',...options};
}
const master=ppt.masters.add('Clinical research');
const titleMaster=ppt.masters.add('Title page');
function layout(name,fields,base=master) {
 const l=ppt.layouts.add(name);l.setParentLayoutId(base.id);
 const obj={id:l.id};
 for(const [key,title,type,index,position,format] of fields) {
   obj[key]=defineLayoutSlot(l,{name:title,type,index,position,style:format,bodySubtitle:type==='subtitle'});
 }
 return obj;
}
const coverL=layout('Study title',[
 ['title','Title','title',0,geo(64,165,775,197),style(39,navy,true)],
 ['sub','Subtitle','subtitle',1,geo(67,385,755,98),style(23,secondary)]],titleMaster);
const layoutA=layout('Chart and interpretation',[
 ['title','Title','title',0,geo(57,26,1166,68),style(33,navy,true)],
 ['sub','Subtitle','subtitle',1,geo(59,99,1162,77),style(20.5,secondary,false,'left',{verticalAlignment:'top'})]]);
const layoutB=layout('Methods and primary evidence',[
 ['title','Title','title',0,geo(47,18,1186,68),style(31,blue,true)],
 ['sub','Subtitle','subtitle',1,geo(49,94,1182,81),style(20,secondary,false,'left',{verticalAlignment:'top'})]]);
const figures=[],tables=[],sources={},equations=[],allNotes=[];
function box(page,name,pos,txt,pt=20,opts={}) {
 if(['Title','Subtitle','Panel heading'].includes(name)&&/[.]\s*$/.test(txt))throw new Error(txt);
 const o=page.shapes.add({name,geometry:'textbox',position:pos,fill:opts.fill||'none',line:clear});
 o.text=txt;
 o.text.style=style(pt,opts.color??ink,opts.bold??false,opts.align??'left',{
   typeface:opts.font??tnr,insets:opts.insets??0,verticalAlignment:opts.va??'middle',
   wrap:opts.wrap??'square'});
 return o;
}
let seq=0;
function page(kind,title,sub,notes) {
 seq++;
 if([title,sub].some(t=>/[.]\s*$/.test(t)))throw new Error('Trailing punctuation in header '+seq);
 const l={A:layoutA,B:layoutB,C:coverL}[kind];
 const p=ppt.slides.add({layoutId:l.id});
 fillLayoutSlot(p,l.title,title);fillLayoutSlot(p,l.sub,sub);
 const {seconds,cues,sources}=notes;
 const prompt=seconds?'建议 '+seconds+' 秒。'+cues[0]:'答问备用。'+cues[0];
 p.speakerNotes.text=makeSpeakerNotesParagraphs({cues:[prompt,...cues.slice(1)],sources});
 allNotes.push({slide:seq,kind,title,sub,seconds,cues,sources});return p;
}
function panel(p,x,w,title,y=193,solid=false,pt=20) {
 return box(p,'Panel heading',geo(x,y,w,49),title,pt,{bold:true,fill:solid?blue:'none',
   color:solid?white:navy, insets:{left:solid?15:0,right:4,top:0,bottom:0}});
}
function footer(p,txt,solid=false,pt=19) {
 const x=solid?0:57,w=solid?1280:1166,pad=solid?49:0;
 return box(p,'Interpretation',geo(x,solid?632:601,w,solid?88:91),txt,pt,{bold:!solid,
     color:solid?white:blue,fill:solid?blue:'none',insets:{top:0,bottom:0,left:pad,right:pad}});
}
function body(p,name,x,y,w,h,t,pt=19,opt={}) {
 return box(p,name,geo(x,y,w,h),t,pt,{va:'top',...opt});
}
function math(p,key,x,y,w,h,formula,pt=22,color=navy) {
 equations.push({slide:seq,key,text:formula,pt,color});
 return box(p,'Equation '+key,geo(x,y,w,h),formula,pt,{align:'center',font:cm,color});
}
function table(p,name,x,y,widths,rowHeight,values,options={}) {
 const rows=values.length, columns=widths.length;
 if (values.some(row=>row.length!==columns))throw new Error(name);
 const h=Array.isArray(rowHeight)?rowHeight:Array(rows).fill(rowHeight);
 const sum=a=>a.reduce((i,j)=>i+j,0);
 const t=p.tables.add({rows,columns,left:x,top:y,width:sum(widths),height:sum(h),
     columnWidths:widths,values});
 t.name=name;
 t.styleOptions={headerRow:false,firstColumn:false,bandedRows:false,bandedColumns:false,totalRow:false,lastColumn:false};
 t.borders.assign({style:'solid',fill:rule,width:.7});
 for(let i=0;i<rows;i++){
   t.rows[i].height=h[i];
   for(let j=0;j<columns;j++){
     const cell=t.getCell(i,j);
     const selected=(options.emphasis||[]).includes(i),hot=(options.hot||[]).includes(i);
     const bg=i===0?pale:hot?orangePale:selected?'#ECF7F5':white;
     const fg=i===0?navy:hot?rust:selected?teal:ink;
     const align=j===0?'left':'center',pt=i===0?(options.headPt||17.5):(options.pt||18.5);
     const isnum= i>0 && /^[∆Δ≤≥±+<>=. (−0-9]/.test(values[i][j]) && !/[a-zA-Z]{3}/.test(values[i][j]);
     const range=t.cells.block({row:i,column:j,rowCount:1,columnCount:1});
     range.assign({margins:{top:2,bottom:2,left:j===0?11:3,right:3},anchor:'center',fill:bg});
     cell.fill=bg; cell.text.style=style(pt,fg,selected||hot||i===0,align,{typeface:isnum?cm:tnr,wrap:'square'});
   }
 }
 tables.push(seq);
 return t;
}
function chart(p,name,pos,labels,series,options) {
 const tf=(pt,fill=ink,font=tnr,bold=false)=>({typeface:font,fontSize:pt*4/3,fill,bold});
 const {format='0.0%',stacked=false,maximum=1,step=.25,source}=options;
 const c=p.charts.add('bar',{position:pos,categories:labels,
   series:series.map(([name,values,fill])=>({name,values,fill,line:clear})),
   barOptions:{direction:'column',grouping:stacked?'stacked':'clustered',gapWidth:options.gap||67,overlap:stacked?100:0},
   hasLegend:true,legend:{position:'bottom',textStyle:tf(16.5)},
   xAxis:{visible:true,position:'bottom',line:{style:'solid',fill:rule,width:1},majorGridlines:null,
       textStyle:tf(16.5,ink,labels.every(v=>/\d/.test(v))?cm:tnr,true),tickLabelPosition:'low'},
   yAxis:{visible:true,position:'left',min:0,max:maximum,majorUnit:step,numberFormatCode:options.axis||'0%',
       textStyle:tf(14,secondary,cm),line:clear,majorGridlines:options.hideGrid?null:{style:'solid',fill:'#D8E1EA',width:.85}},
   dataLabels:{showValue:options.showValue!==false,showSeriesName:false,showCategoryName:false,
     position:stacked?'center':'outEnd',numberFormatCode:format,textStyle:tf(options.font||16.5,stacked?white:navy,cm,true)},
   chartLine:clear,chartFill:white,plotAreaFill:white,plotAreaLine:clear});
 c.name=name;
 figures.push(seq);
 sources['ppt/slides/charts/chart'+figures.length+'.xml']=source;
 return c;
}
async function photo(p,idx,pos,alt) {
 const buffer=execFileSync(py,['-X','utf8','-B',path.join(here,'office_math.py'),'photo',String(idx)],{cwd:project,maxBuffer:4e6});
 p.images.add({blob:buffer.buffer.slice(buffer.byteOffset,buffer.byteOffset+buffer.byteLength),contentType:'image/png',fit:'contain',position:pos,alt});
}
const notes=JSON.parse(await fs.readFile(path.join(here,'notes.json'),'utf8'));
const useNote=()=>notes[seq];
const cover=page('C','Skin type, age and errors in skin lesion classification',
  'Does better overall discrimination mean smaller gaps between groups?',useNote());
box(cover,'Course',geo(65,49,755,52),'BME1323   Medical Statistics and Data Analysis',19,{bold:true,color:blue});
box(cover,'Author',geo(65,533,690,47),'Mengyao Dai',23,{bold:true,color:navy});
box(cover,'Institution and date',geo(65,582,736,54),'ShanghaiTech University     /     30 December 2026',18,{color:secondary});
await photo(cover,0,geo(905,35,263,263),'Benign nevus from PAD-UFES-20');
await photo(cover,6,geo(905,357,263,263),'Malignant basal cell carcinoma from PAD-UFES-20');
box(cover,'Benign lesion caption',geo(838,303,398,41),'Benign nevus',17.5,{align:'center',color:secondary});
box(cover,'Malignant lesion caption',geo(818,628,438,41),'Basal cell carcinoma',17.5,{align:'center',color:secondary});

{
 const p=page('A','Two cohorts highlight different classification errors',
    'We assessed missed malignancies by skin type in DDI and false alarms by age in PAD',useNote());
 panel(p,58,535,'DDI   /   Skin type [1]');
 panel(p,658,555,'PAD-UFES-20   /   Age [2]');
 body(p,'Skin cohort',58,260,541,71,'651 images, including 166 malignant images. Patient identifiers were unavailable.',19);
 body(p,'Age cohort',658,260,560,87,'1,236 lesions from 966 patients. The age analysis retained 1,224 lesions from 961 patients.',19);
 body(p,'Sensitivity heading',58,365,535,42,'Sensitivity among malignant images',20,{bold:true,color:ocean});
 body(p,'Specificity heading',658,365,566,42,'Specificity among benign lesions',20,{bold:true,color:teal});
 table(p,'Malignant DDI images by Fitzpatrick type',58,422,[168,121,127,126],61,
     [['Skin type','I–II','III–IV','V–VI'],['Malignant','45','73','48']],{pt:18.5,headPt:17});
 table(p,'Benign PAD lesions by age',658,422,[161,130,137,136],61,
     [['Age (years)','<50','50–64','≥65'],['Benign','180','109','115']],{pt:18.5,headPt:17});
 footer(p,'For both comparisons, we subtract the first group’s rate from the last. A negative gap means fewer correct decisions in the last group.');
}
{
 const p=page('B','We fixed the decision threshold before each test',
    'Five outer folds measured performance. Four inner folds selected the model settings and the threshold using only the outer training data',useNote());
 panel(p,48,653,'What happens to each observation?',185,true);
 panel(p,735,497,'How do we make a decision?',185,true);
 table(p,'Nested evaluation by cohort',48,238,[179,208,266],[53,64,65,71,68],[
  ['Stage','DDI','PAD'],
  ['Split by','Image','Patient'],
  ['Fit on','Images','Images'],
  ['Score each','Image','Lesion, after averaging probabilities'],
  ['Resample','Images within strata','Patients with all their lesions']
 ],{pt:17,headPt:17.5});
 body(p,'Threshold target',745,253,480,95,'Choose the closest attainable specificity at or above 80% on the inner predictions.',18.5);
 math(p,'decision',747,351,475,73,'p ≥ τ  ⇒  malignant',23,blue);
 body(p,'Out of fold interpretation',745,442,482,125,'Within a fold, one cutoff applies to every group. Test specificity can differ from the target.',18.5);
 footer(p,'We used 50,000 paired bootstrap draws for 95% intervals, keeping the predictions and thresholds fixed. [3, 4]',true,18.5);
}
{
 const p=page('A','Deep features improved ranking over global color',
    'We used logistic regression with each of three inputs. The two deep encoders kept their pretrained weights fixed. [5, 6]',useNote());
 panel(p,57,670,'Overall ROC AUC by cohort');
 panel(p,780,432,'ResNet-50 minus color');
 chart(p,'AUC estimates',geo(54,255,679,320),['DDI','PAD'],[
   ['Color',aucs('M1'), '#526C83'],
   ['ResNet-50',aucs('M4a'),ocean],
   ['ViT-B/16',aucs('M4b'),teal]],{maximum:1.1,hideGrid:true,step:.25,format:'0.000',axis:'0.00',gap:80,
     source:'DDI and PAD main analysis. Overall ROC AUC from pooled out-of-fold scores, one image or lesion per observation.'});
 body(p,'Paired AUC gains',780,259,438,50,'Paired AUC change (95% CI)',18.5,{color:secondary});
 body(p,'DDI AUC change',780,319,436,56,'DDI     +0.138  [0.079, 0.197]',20,{bold:true,color:blue});
 body(p,'PAD AUC change',780,390,436,56,'PAD    +0.058  [0.036, 0.081]',20,{bold:true,color:teal});
 body(p,'AUC interpretation',780,462,444,115,'Each gain had a Holm-adjusted p < 0.001 across five comparisons with color.',18.5);
 footer(p,'Which malignancies did the models miss at the chosen threshold? We counted detections by skin type.');
}
{
 const p=page('B','The DDI sensitivity gap remained uncertain',
   'Among malignant images, the ResNet-50 model detected 92 of 166, compared with 43 for the color model. The two extreme skin groups were small',useNote());
 panel(p,48,675,'Detections among malignant images',185,true);
 panel(p,758,474,'Change in the signed gap',185,true);
 table(p,'DDI sensitivity by Fitzpatrick skin type',48,237,[190,153,164,168], [55,64,64,64],[
  ['Image features','FST I–II','FST III–IV','FST V–VI'],
  ['Color','18 / 45','17 / 73','8 / 48'],
  ['ResNet-50','27 / 45','34 / 73','31 / 48'],
  ['ViT-B/16','24 / 45','36 / 73','23 / 48']
 ],{emphasis:[2],pt:18,headPt:17.5});
 body(p,'FST definition',51,508,671,93,'Fitzpatrick skin type (FST) groups define the contrast. We subtract sensitivity in I–II from V–VI.',17.5);
 body(p,'Color gap',766,254,458,69,'Color   −23.3 percentage points (pp)',18.5,{color:secondary});
 body(p,'ResNet gap',766,327,465,60,'ResNet-50      +4.6 pp',24,{bold:true,color:teal});
 body(p,'ResNet interval',766,393,468,61,'95% CI    −15.0 to +24.0 pp',18.5);
 body(p,'Paired change',766,473,456,129,'The gap shifted by +27.9 pp. Holm adjustment for five comparisons with color gave p = 0.100.',17.5);
 footer(p,'The model detected more malignancies. The interval still allows a substantial sensitivity deficit in FST V–VI.',true,19);
}
{
 const p=page('B','Specificity fell from 87.2% to 72.2% across age groups',
  'ResNet-50 achieved an AUC of 0.919 across 1,236 PAD lesions. The age comparison used 404 benign lesions from 349 patients',useNote());
 panel(p,48,683,'Which benign lesions did the model flag?',187,true);
 panel(p,763,469,'Oldest minus youngest',187,true);
 table(p,'PAD confusion counts by age',48,241,[148,118,127,133,157], [53,58,58,58],[
   ['Age (years)','Benign','Correct','Flagged','Specificity'],
   ...pad.groups.map((g,j)=>{const a=pad.models.M4a.groups[g];
     return [['<50','50–64','≥65'][j],String(a.n),String(a.correct),String(a.n-a.correct),dec(100*a.point,1)+'%']})],
   {pt:18.5,headPt:17,hot:[3]});
 body(p,'Meaning of specificity',50,498,677,109,'Specificity is the fraction of benign lesions classified correctly. The false-positive rate rose from 12.8% to 27.8%.',18.5);
 math(p,'specificity',763,244,469,103,'Δ Specificity = '+fractions('M4a')[2]+' − '+fractions('M4a')[0],22);
 box(p,'Age contrast',geo(765,352,463,77),'−15.05 pp',38,{font:cm,color:rust,align:'center'});
 body(p,'Interval and multiplicity',763,436,469,74,'95% CI   −25.04 to −5.40 pp\nHolm-adjusted p = 0.0139',18.5,{align:'center'});
 body(p,'Adjustment size',770,525,458,97,'We resampled patients and adjusted for six models at this threshold.',17.5,{color:secondary});
 footer(p,'In the oldest group, ResNet-50 corrected 16 false alarms from the color model and introduced 16 others.',true,18.5);
}
{
 const p=page('A','Benign diagnoses differed sharply by age',
   'Nevus cases made up 90% of benign lesions below age 50. At age 65 or older, nearly 95% of benign lesions were seborrheic keratoses',useNote());
 panel(p,57,565,'Share of benign lesions');
 panel(p,671,549,'Specificity gap by case mix');
 chart(p,'Benign case mix',geo(56,244,555,338),['<50','50–64','≥65'],[
   ['Nevi',[162/180,43/109,6/115],ocean],['Seborrheic keratoses',[18/180,66/109,109/115],rust]
 ],{stacked:true,step:.25,format:'0%',showValue:false,gap:74,
   source:'PAD-UFES-20 age cohort. Benign diagnoses by age. Nevi: 162, 43, 6. Seborrheic keratoses: 18, 66, 109.'});
 table(p,'Oldest minus youngest under reweighting',670,249,[240,174,139],[55,54,54,54],[
  ['Mix (gap in pp)','ResNet-50','ViT-B/16'],['Observed','−15.0','−13.4'],
  ['Common weights','−16.1','−12.8'],['Keratoses only','−10.9','−5.3']
 ],{pt:17.5,headPt:17});
 body(p,'Precision of standardized contrasts',672,485,547,101,'At common weights, six nevi account for 52.2% of the oldest group’s estimate.',18);
 footer(p,'For ResNet-50, the standardized 95% interval ran from −41.7 to +5.6 pp. Six older nevi leave the estimate imprecise.');
}
{
 const p=page('A','Adding age widened the specificity gap',
   'The proportion malignant rose from 36.6% below age 50 to 77.8% at age 65 or older. Age alone yielded an AUC of 0.706',useNote());
 panel(p,57,684,'PAD results with and without recorded age');
 panel(p,785,428,'What changed?');
 table(p,'Age features and PAD gaps',57,254,[165,195,112,199],[53,57,57,57,57],[
  ['Model','Input','AUC','Gap (pp)'],
  ['ResNet-50','Image','0.919','−15.0'],
  ['ResNet-50','Image + age','0.926','−25.2'],
  ['ViT-B/16','Image','0.954','−13.4'],
  ['ViT-B/16','Image + age','0.955','−24.9']
 ],{hot:[2,4],pt:18});
 body(p,'Effect size',788,252,426,78,'−10.1 pp',35,{color:rust,font:cm});
 body(p,'Interpretation',788,345,430,119,'AUC rose by 0.007. The ResNet-50 gap widened by 10.1 pp (Holm p < 0.001).',18);
 body(p,'Threshold stability',788,473,430,115,'Both deep models had lower specificity at age 65 or older under all six rules.',17.5,{color:secondary});
 footer(p,'Age helped predict malignancy in this sample. Could we narrow the gap using only images at prediction time?');
}
{
 const p=page('B','Two strategies had different effects on AUC',
   'Fusion added color and contrast to ResNet-50. Group DRO gave more weight to groups with high training loss in the ViT classifier. [7]',useNote());
 panel(p,48,711,'PAD outcomes with image-only prediction',184,true);
 panel(p,790,442,'How did AUC change?',184,true);
 table(p,'Paired mitigation candidates and baselines',48,238,[268,115,146,182],[56,61,61,61,61],[
  ['Model','AUC','Gap (pp)','Lowest spec.'],
  ...[['ResNet-50','M4a'],['ResNet-50 + color','M2+M4a'],['ViT-B/16','M4b'],['ViT + Group DRO','M4b_A2_GroupDRO']]
    .map(([name,m])=>{const v=pad.models[m];return [name,dec(v.auc.point),pp(v.gap.point),dec(100*v.minimum.point,1)+'%']})
 ],{emphasis:[2,4],pt:17.5,headPt:17});
 body(p,'Fusion gain',794,253,432,43,'Feature fusion',19,{color:blue,bold:true});
 body(p,'Fusion 95% interval',794,302,435,63,'+0.023   [ +0.013, +0.033 ]',19.5);
 body(p,'DRO loss',794,385,432,49,'Group DRO',19,{color:blue,bold:true});
 body(p,'DRO 95% interval',794,432,435,62,'−0.0077 [−0.0115, −0.0041]',19.5);
 body(p,'Meaning of limits',794,508,440,100,'These are paired AUC changes with 95% confidence intervals.',17.5,{color:secondary});
 body(p,'DRO expansion',49,559,712,53,'DRO = distributionally robust optimization',17.5,{color:secondary});
 footer(p,'Fusion shifted the age gap by +5.46 pp. The 95% interval of −1.51 to +12.60 pp includes zero.',true,19);
}
{
 const p=page('A','Group DRO shifted the lowest rate to middle age',
   'ViT flagged 11 fewer benign lesions in the oldest group and 5 more in the youngest. The signed gap moved from −13.4 to −1.0 pp',useNote());
 panel(p,57,648,'Specificity by age');
 panel(p,767,449,'Three measures of change');
 chart(p,'Specificity before and after Group DRO',geo(56,252,665,333),['<50','50–64','≥65'],[
     ['ViT-B/16',rates('M4b'),rust],
     ['ViT + Group DRO',rates('M4b_A2_GroupDRO'),teal]
  ],{maximum:1.01,step:.25,gap:71,font:15.5,source:'PAD age analysis. Correct benign calls before training adjustment: 154/180, 84/109, 83/115. After adjustment: 149/180, 87/109, 94/115.'});
 table(p,'Three changes by training strategy',746,252,[212,80,194],[64,63,63,63],[
    ['Measure','pp','95% interval'],['Signed change','+12.3','+6.2 to +19.0'],['Range reduction','+10.4','−22.2 to +32.6'],['Lowest rate gain','+7.6','−11.6 to +26.8']
  ],{emphasis:[1],pt:16.5,headPt:16.5});
 body(p,'Three group range',752,518,477,85,'The signed change had Holm p = 0.0014. The other two intervals allow losses.',17,{color:secondary});
 footer(p,'Across ten splits of the same patients, Group DRO narrowed the range and lowered AUC every time. The lowest rate increased in nine splits.',false,18.5);
}
{
 const p=page('A','An AUC gain can coexist with unequal error rates',
    'In both cohorts, the deep models ranked cases more accurately than the global color model',useNote());
 body(p,'Skin result',59,208,246,91,'Skin type',25,{bold:true,color:blue});
 body(p,'Skin takeaway',335,206,876,112,'ResNet-50 detected more malignancies in DDI. With only 45 and 48 malignant images in the extreme groups, a meaningful gap remains possible.',20);
 body(p,'Age result',59,356,246,86,'Age',25,{bold:true,color:blue});
 body(p,'Age takeaway',335,352,876,110,'In PAD, both deep models flagged a larger share of benign lesions in the oldest group. Adding age widened each gap with little gain in AUC.',20);
 body(p,'Priority',59,492,246,80,'Next test',25,{bold:true,color:teal});
 body(p,'Next external cohort',335,491,876,107,'Test color-feature fusion on new patients with the decision rule fixed in advance. Report every group’s false positives and the lowest specificity.',20);
 footer(p,'Color fusion raised AUC in all ten PAD splits. The age gap narrowed in nine splits and widened in one.');
}

{
 const p=page('B','How did all six models compare?',
   'AUC uses all 651 DDI images or 1,236 PAD lesions. The gaps compare the extreme groups at the same training specificity target of 80%',useNote());
 table(p,'Six classifiers with AUC and demographic gaps',49,191,[110,344,156,216,145,211], [62,52,52,52,52,52,52],[
  ['Model','Features and classifier','DDI AUC','DDI gap (pp)','PAD AUC','PAD gap (pp)'],
  ...models.map((m,i)=>[m,labels[i],...([ddi,pad].flatMap(d=>[dec(d.models[m].auc.point),pp(d.models[m].gap.point)]))])
 ],{pt:17.5,headPt:17.5,emphasis:[5,6]});
 footer(p,'DDI compares sensitivity in FST V–VI and I–II. PAD compares specificity at ages 65 or older and below 50. Values are in percentage points (pp).',true,18);
}
{
 const p=page('B','Both deep models had negative gaps under all six rules',
   'Each entry compares specificity at age 65 or older with specificity below 50. The direction was stable, while statistical support varied by rule',useNote());
 table(p,'PAD operating point analysis',48,178,[400,221,167,222,172],[61,52,52,52,52,52,52],[
  ['Training rule','ResNet gap (pp)','Holm p','ViT gap (pp)','Holm p'],
  ...[['Specificity ≥ 0.80','spec=0.80'],['Sensitivity ≥ 0.80','sens=0.80'],['Accuracy nearest 0.75','acc=0.75'],
      ['Fixed threshold of 0.50','tau=0.50'],['Maximum Youden index','youden_max'],
      ['Youden index nearest 0.50','youden_aligned_J0.50']]
   .map(([a,k])=>[a,...['M4a','M4b'].flatMap(m=>{const z=pad.policies[k][m];return [pp(z.point),dec(z.p_holm,4)]})])
 ],{pt:17.5,headPt:17,emphasis:[1]});
 math(p,'youden',87,560,1106,60,'J = Sensitivity + Specificity − 1 = 2 × Balanced accuracy − 1',20);
 footer(p,'Within each row, the Holm adjustment covers all six models. The aligned Youden rule also required at least 50% specificity.',true,18);
}
{
 const p=page('B','The AUC comparison matters at a margin of 0.01',
   'Pooled AUC includes pairs scored by different fitted models. Within-fold AUC uses only pairs scored by the same fitted model',useNote());
 math(p,'noninferiority',95,165,1090,66,'L₉₅%(Δ AUC) > −δ',24,blue);
 table(p,'Noninferiority sensitivity analysis',48,246,[342,350,162,165,163],[57,57,57,57,57],[
   ['Comparison','AUC change (95% CI)','δ = 0.01','δ = 0.02','δ = 0.03'],
   ['Fusion, pooled','+0.0231 [0.0132, 0.0333]','Yes','Yes','Yes'],
   ['Fusion, within fold','+0.0236 [0.0135, 0.0339]','Yes','Yes','Yes'],
   ['Group DRO, pooled','−0.0077 [−0.0115, −0.0041]','No','Yes','Yes'],
   ['Group DRO, within fold','−0.0045 [−0.0083, −0.0011]','Yes','Yes','Yes']
 ],{pt:17,headPt:17,emphasis:[3,4]});
 body(p,'Interval scope',53,547,1171,70,'A “Yes” means the lower limit of the paired 95% interval exceeds the negative margin.',18);
 footer(p,'For Group DRO, only the within-fold comparison cleared the 0.01 margin. Both comparisons cleared 0.02.',true,18.5);
}
{
 const p=page('A','Scaling changed probabilities but kept decisions',
   'Each outer fold had its own temperature. We transformed the decision threshold with the same temperature. [8]',useNote());
 table(p,'Calibration before and after scaling',58,218,[325,228,184,212,216],[64,68,68,68,68],[
   ['Group DRO model','Calibration','AUC','Brier score','10-bin ECE'],
   ...[[ddi,'DDI ResNet-50'],[pad,'PAD ViT-B/16']].flatMap(([d,t])=>['raw','temperature'].map((k,j)=>{
      const key=j?'Temperature':d.comparisons.temperature.Temperature.reference;
      const c=d.calibration[k];
      return [t,j?'Scaled':'Original',dec(d.models[key].auc.point),dec(c.brier,4),dec(c.ece10,4)]
   }))
 ],{emphasis:[2,4],pt:18,headPt:17.5});
 footer(p,'Brier score and expected calibration error (ECE) both fell. No decisions changed across 651 DDI images or 1,236 PAD lesions.',false,19);
}
{
 const p=page('A','Why is the DDI comparison uncertain?',
   'Only 45 malignant images were available in FST I–II and 48 in FST V–VI. Restricting the diagnoses made the comparison smaller still',useNote());
 panel(p,56,622,'Malignant images in the two groups');
 table(p,'DDI malignant diagnosis restrictions',57,259,[338,127,154],[58,70,70,70],[
  ['Analysis','I–II','V–VI'],['All diagnoses','45','48'],['Eight shared diagnoses','33','43'],['Also remove MF','30','17']
 ],{pt:18,headPt:17});
 panel(p,731,490,'Power to detect a deficit');
 body(p,'Power estimate',733,257,480,72,'30.2%',35,{font:cm,color:rust});
 body(p,'Power interpretation',733,344,490,201,'For a 15 pp deficit, this two-proportion approximation uses a 60% reference sensitivity and a two-sided 5% test. At 80% power, the minimum detectable deficit is about 29 pp.',18);
 footer(p,'Mycosis fungoides (MF) accounted for 26 of the 48 malignant images in FST V–VI. A wide interval leaves room for important differences.',false,18.5);
}
{
 const p=page('B','The same error count can hide different lesions',
   'All three models flagged 32 of the 115 benign lesions in the oldest PAD group. Compare each deep model with the global color classifier',useNote());
 table(p,'Paired outcomes in the oldest group',48,210,[225,217,174,198,190,178],[69,71,71],[
   ['Candidate','Both correct','Both wrong','Corrected','Introduced','Correct now'],
   ...[['ResNet-50','M4a'],['ViT-B/16','M4b']].map(([name,key])=>{const v=pad.counts['>=65'].models[key];
     return [name,...[v.correct_both,v.wrong_both,v.gained_vs_M1,v.lost_vs_M1,v.correct].map(String)]})
 ],{pt:18,headPt:17,emphasis:[1]});
 body(p,'Pair explanation',54,461,1161,135,'In the youngest group, ResNet-50 corrected 20 errors and introduced 12. Its eight extra correct calls raised specificity by 4.44 pp. The oldest group had no net change.',20);
 footer(p,'The age gap widened by 4.44 pp because the youngest group gained. The paired change had Holm p = 0.885.',true,18.5);
}
{
 const p=page('B','Which part of each intervention mattered?',
   'We held feature scaling fixed for fusion. For Group DRO, we kept the optimizer and tuning rule and changed how the training loss was weighted',useNote());
 table(p,'Matched controls in PAD',48,213,[244,290,199,239,210],[66,69,69,69],[
  ['Candidate','Reference','AUC change','Gap change (pp)','Gap Holm p'],
  ['Color fusion','Scaled ResNet-50','+0.0198','+6.01','0.1862'],
  ['ViT + Group DRO','Equal image weights','−0.0075','+10.60','0.0015'],
  ['ViT + Group DRO','Equal cell weights','−0.0059','+4.03','0.1127']
 ],{pt:17.5,headPt:17,emphasis:[3]});
 body(p,'Control interpretation',51,508,1172,106,'A cell combines an age group and an outcome. Equal cell weights give each image in a small cell more influence.',19);
 footer(p,'The evidence for an extra gain from adapting the six cell weights was weak.',true,19);
}
{
 const p=page('A','References',
   'Title slide photographs by Pacheco et al., PAD-UFES-20, version 1 (CC BY 4.0)',useNote());
 const refs=[
  ['[1]  Daneshjou R et al. Disparities in dermatology AI performance on a diverse, curated clinical image set.','Science Advances, 2022.  doi.org/10.1126/sciadv.abq6147'],
  ['[2]  Pacheco AGC et al. PAD-UFES-20, a skin lesion dataset collected from smartphones.','Data in Brief, 2020.  doi.org/10.1016/j.dib.2020.106221    •    Data  doi.org/10.17632/zr7vgbcyr2.1'],
  ['[3]  Varma S, Simon R. Bias in error estimation when using cross-validation for model selection.','BMC Bioinformatics, 2006.  doi.org/10.1186/1471-2105-7-91'],
  ['[4]  Holm S. A simple sequentially rejective multiple test procedure.','Scandinavian Journal of Statistics, 1979, 6(2), 65–70.'],
  ['[5]  He K et al. Deep residual learning for image recognition.','CVPR, 2016.  doi.org/10.1109/CVPR.2016.90'],
  ['[6]  Dosovitskiy A et al. An image is worth 16×16 words.','ICLR, 2021.  arxiv.org/abs/2010.11929'],
  ['[7]  Sagawa S et al. Distributionally robust neural networks for group shifts.','ICLR, 2020.  arxiv.org/abs/1911.08731'],
  ['[8]  Guo C et al. On calibration of modern neural networks.','ICML, 2017.  proceedings.mlr.press/v70/guo17a.html']];
 refs.forEach(([r,t],i)=>{
   body(p,'Reference '+(i+1),60,180+i*65,1162,32,r,16,{bold:true});
   body(p,'Publication '+(i+1),103,208+i*65,1125,32,t,15.5,{color:secondary});
 });
}
if(seq!==notes.length || notes.reduce((v,s)=>v+s.seconds,0)>480)throw new Error('Timing or page count');
const candidatePath=path.join(tmp,'candidate.pptx');
await fs.writeFile(path.join(tmp,'talk.json'),JSON.stringify({allNotes,equations,figures,tables,sources},null,2));
if(!process.argv.includes('--finalize-existing')){
await (await PresentationFile.exportPptx(ppt)).save(path.join(tmp,'editable.pptx'));
execFileSync(py,['-X','utf8','-B',path.join(here,'office_math.py'),'prepare'],{cwd:project,stdio:'inherit'});
}
console.log('Candidate ready:',seq,'slides,',figures.length,'charts,',tables.length,'tables.');
if(process.argv.includes('--preview'))process.exit(0);
const trial=process.argv.indexOf('--validate');
const version=trial===-1?'talk':process.argv[trial+1];
const out=trial===-1?path.join(project,'deliverables/ieee/presentation/BME1323_Fairness_EN.pptx'):path.join(tmp,'verified',version+'.pptx');
await fs.mkdir(path.dirname(out),{recursive:true});
const uniqueTables=Array.from(new Set(tables));
const options={
 workspaceDir:project,candidatePath,finalPath:out,pythonExecutable:RUNTIME_PYTHON,
 integrityValidatorPath:path.join(SKILL_DIR,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(SKILL_DIR,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry',
    ...uniqueTables.flatMap(k=>['--require-native-table-slide',String(k)])],
 requiredNativeTableOwnerSlides:uniqueTables,requiredNativeChartOwnerSlides:figures,
 fontPolicy,
 verifyArtifactToolImport:true,receiptPath:path.join(tmp,version+'.validation.json')
};
const result=await finalizePresentation(options);
console.log('Saved',out);
