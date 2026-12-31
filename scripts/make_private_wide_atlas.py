"""Render the R1-DESC-01 checkpointed results with the 59 source photos, locally only."""

import json

from PIL import Image, ImageDraw, ImageFont, ImageOps

from exw.data.fseries import ROOT, digest, safe

RUN=ROOT/'results/next_phase/r1_descriptive'
INK='#163247'


def main():
    sources=sorted(RUN.glob('image_*.json'))
    if len(sources)!=59 or not (RUN/'summary.json').is_file():
        raise ValueError('Expected all 59 audited replay checkpoints')
    f=ImageFont.load_default(size=22)
    big=ImageFont.load_default(size=33)
    pages=[]
    for start in range(0,len(sources),6):
        page=Image.new('RGB',(1700,2120),'#f0f4f7')
        draw=ImageDraw.Draw(page)
        draw.text((42,31),'EXW | PRIVATE WIDE-VIEW PHOTO ATLAS',font=big,fill=INK)
        draw.text((42,83),'Exploratory draft labels, frozen synthetic-trained CB controls. Risk is marked tile share.',font=f,fill=INK)
        for pos,entry in enumerate(sources[start:start+6]):
            rows=json.loads(entry.read_bytes()); row=rows[0]
            assert len(rows)==3 and all(r['sha256']==row['sha256'] for r in rows)
            path=safe(ROOT/row['path'])
            assert digest(path)==row['sha256']
            x=40+820*(pos%2); y=135+640*(pos//2)
            draw.rounded_rectangle((x,y,x+793,y+615),radius=14,fill='white')
            with Image.open(path) as pic:
                img=ImageOps.contain(ImageOps.exif_transpose(pic).convert('RGB'),(748,440))
                page.paste(img,(x+22+(748-img.width)//2,y+20+(440-img.height)//2))
            draw.text((x+22,y+475),f'{start+pos+1:02d}   {row["cohort"].replace("_"," ")}',font=big,fill=INK)
            for i,r in enumerate(rows):
                decision='FLAGGED' if r['alert'] else 'BELOW CUTOFF'
                caption=f'CB seed {r["seed"]}: R {r["risk"]:.1%} | {r["marked"]}/{r["tiles"]} tiles | {r["clusters"]} clusters | {decision}'
                draw.text((x+22,y+520+27*i),caption,font=f,fill='#9f4741' if r['alert'] else '#197066')
        draw.text((42,2076),f'Research copy · do not publish source photographs | page {len(pages)+1}',font=f,fill=INK)
        pages.append(page)
    with (RUN/'wide_photo_atlas.pdf').open('xb') as stream:
        pages[0].save(stream,format='PDF',save_all=True,append_images=pages[1:],resolution=185,quality=88)
    print(f'Wrote {len(pages)} pages, {len(sources)} photos and 177 saved predictions')


if __name__=='__main__':
    main()
