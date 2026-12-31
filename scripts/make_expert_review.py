"""B8-01: generate private expert contact sheets from the screened R0 inventory."""

import csv
import json
from collections import Counter

from PIL import Image, ImageDraw, ImageFont, ImageOps

from exw.data.fseries import ROOT, digest, read_rows, safe

OUT=ROOT/'results/next_phase/b8_review'
FIELDS=['review_id','source_path','sha256','phash_group','capture_component','source','host',
        'existing_label','existing_provenance','review_label','review_status','reviewer','review_notes']


def main():
    rows={}
    for r in read_rows(ROOT/'data/real_manifest.csv'):
        rows.setdefault(r['sha256'],r)
    photos=sorted(rows.values(),key=lambda r:(r['source']!='wide',r['source'],r['host'],r['path']))
    boxes=json.loads(safe(ROOT/'data/raw/real_farm/boxes.json').read_bytes())
    out=[]; fields=[]; counts=Counter(); font=ImageFont.load_default(size=15)
    sheet=None
    OUT.mkdir(exist_ok=False)
    for i,r in enumerate(photos):
        if i%48==0:
            if sheet is not None: sheet.save(OUT/f'sheet_{i//48:03}.jpg',quality=89)
            sheet=Image.new('RGB',(1800,1530),'#f0f4f7'); draw=ImageDraw.Draw(sheet)
            draw.text((20,12),'PRIVATE EXPERT REVIEW | EXISTING LABELS ARE PROVISIONAL',font=font,fill='#183953')
        path=safe(ROOT/r['path'])
        if digest(path)!=r['sha256']:
            raise ValueError('R0 file changed')
        review_id=f'R{i+1:04}'
        sx=(i%6)*300; sy=(i%48//6)*185+35
        with Image.open(path) as img:
            orig=ImageOps.exif_transpose(img).convert('RGB')
            scale=min(280/orig.width,140/orig.height)
            thumb=orig.resize((max(1,round(orig.width*scale)),max(1,round(orig.height*scale))))
            sheet.paste(thumb,(sx+10,sy))
            if r['path'].startswith('data/raw/'):
                for b in boxes.get(path.name,[]):
                    x0,y0,x1,y1=[b[k] for k in ('x0','y0','x1','y1')]
                    if 0<=x0<x1<=orig.width and 0<=y0<y1<=orig.height:
                        draw.rectangle((sx+10+x0*scale,sy+y0*scale,sx+10+x1*scale,sy+y1*scale),outline='#fd713f',width=3)
                        counts['boxes_drawn']+=1
                    else:
                        counts['boxes_invalid']+=1
        draw.text((sx+10,sy+143),f'{review_id}  {r["source"]} / {r["host"]}',font=font,fill='#183953')
        draw.text((sx+10,sy+160),f'{r["label"]} | {r["provenance"]}',font=font,fill='#536677')
        out.append(dict(review_id=review_id,source_path=r['path'],sha256=r['sha256'],phash_group=r['phash_group'],
            capture_component=r['capture_component'],source=r['source'],host=r['host'],existing_label=r['label'],
            existing_provenance=r['provenance'],review_label='',review_status='',reviewer='',review_notes=''))
        if r['metadata_conflict']=='yes' or not r['capture_component'] or r['label']=='unknown':
            fields.append(dict(review_id=review_id,label_conflict=r['metadata_conflict']=='yes',
                missing_capture_group=not r['capture_component'],unlabelled=r['label']=='unknown'))
        counts['label_conflicts']+=r['metadata_conflict']=='yes'
        counts['unknown_capture']+=not r['capture_component']
    n_sheets=(len(photos)+47)//48
    if sheet is None:
        raise ValueError('Empty R0 inventory')
    sheet.save(OUT/f'sheet_{n_sheets:03}.jpg',quality=89)
    with (OUT/'expert_labels_blank.csv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS); writer.writeheader(); writer.writerows(out)
    (OUT/'qa_flags.json').write_text(json.dumps(fields,indent=2),encoding='utf-8')
    summary=dict(id='B8-01',unique_photos=len(photos),sheets=n_sheets,phash_groups=len({r['phash_group'] for r in photos}),
                 review_flags=len(fields),counts=counts)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
