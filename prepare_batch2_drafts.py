import json,hashlib,shutil
from pathlib import Path
from src.workwear_labels import validate_annotation
r=Path('outputs/workwear_batch2')
source=Path('C:/Users/Administrator/Downloads/workwear_batch2_review.json')
shutil.copyfile(source,r/'user_review.json')
data=json.loads(source.read_text(encoding='utf-8-sig'))
drafts={
'P16368412':([.335,.217,.844,.704],'jacket','upper_body','orange_black','present','橙黑拼色工作外套；躯干和袖子有连续银灰条带，衣襟与袖口可见。'),
'P36840576':([.197,.562,.536,.83],'long_sleeve','upper_body','blue','unknown','前景人员蓝色长袖，翻领、胸袋和工作服标识，胸部及下摆有横带；横带材料性能不能由照片确认。'),
'P35390341':([.178,.463,.861,1.0],'unknown','upper_body','dark_green','present','深色长袖上有肩部延伸至躯干的亮色银灰条带；不能确定条带独立穿戴还是缝在上衣上。'),
'P9322228':([.371,.866,.543,1.0],'vest','torso','orange','unknown','背部橙色无袖衣身和边缘可见，下部出框；当前可见部分不能确认反光条。')}
for row in data['samples']:
 p=(r/row['path']).resolve()
 assert p.is_relative_to(r.resolve())
 assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
 row.update(sample_id=row['id'],source_image_id=row['sha256'],scene_group=None,split='unassigned',annotations=[],training_eligible=False,annotation_status='not_selected',scope_note=row['reviewed_description'])
 if row['review_status']=='approved':
  b,style,region,color,reflect,evidence=drafts[row['id']]
  a=dict(workwear='present',style=style,visible_region=region,color=color,reflective_appearance=reflect,evidence=evidence,visible_garment_box=b,person_id='P1',review_status='draft',annotation_origin='assistant_visual_draft',coverage='foreground_target_only_not_exhaustive')
  validate_annotation(a);row['annotations']=[a];row['annotation_status']='draft'
  row['scope_note']=evidence+' 此框为助手草稿，尚待框级复核；背景人员未完整标注。'
(r/'annotation_drafts.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
print('Imported: 4 approved, 5 excluded; 4 visual draft boxes; 0 training eligible')
