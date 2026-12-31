"""S1-RTL-01: build an isolated, descriptor-matched small-width S0/RTL trial."""

import json
import re

from exw.hw_export import ROOT, check, describe, encode_mem, json_bytes, manifest, sha, table

if __package__:
    from .make_golden_vectors import generate
    from .pack_hw_roms import pack
else:
    from make_golden_vectors import generate
    from pack_hw_roms import pack

BASE=ROOT/'results/next_phase/s1_small'


def build_sources(spec, rom):
    top=(ROOT/'fpga/rtl/tilecnn_top.sv').read_text(encoding='utf-8')
    bench=(ROOT/'fpga/tb/tb_layers.sv').read_text(encoding='utf-8')
    pool=spec['layers'][9]
    ch=pool['out_channels']
    check(spec['peak_output_bytes']<=73728, 'Activation bank capacity exceeded')
    for section in ('m_mem','s_mem'):
        top,count=re.subn(rf'({section} \[0:)743(\];)',rf'\g<1>{rom["padded_channels"]-1}\2',top)
        check(count==1,'Expected one packed requant store')
    top=top.replace(".ch(9'd256)",f".ch(9'd{ch})")
    bench=bench.replace('[0:743]',f'[0:{rom["padded_channels"]-1}]')
    bench=bench.replace('6 * 6 * 256',f'6 * 6 * {ch}').replace('out_n = 256;',f'out_n = {ch};')
    bench=bench.replace("ap_ch = 9'd256",f"ap_ch = 9'd{ch}")
    for lid,(l,m) in enumerate(zip(spec['layers'],rom['layers'],strict=True)):
        if m['mode'] is None:
            continue
        ih,iw=l['input_shape'][1:3] if len(l['input_shape'])==4 else (1,1)
        oh,ow=l['output_shape'][1:3] if len(l['output_shape'])==4 else (1,1)
        use=dict(mode=(2,m['mode']),in_h=(9,ih),in_w=(9,iw),out_h=(9,oh),out_w=(9,ow),
                in_ch=(9,l['in_channels']),out_ch=(9,l['out_channels']),stride=(2,m['stride']),
                pad_top=(3,m['pad_top']),pad_left=(3,m['pad_left']),w_base=(13,m['w_base']),
                g_base=(7,m['g_base']),ch_base=(10,m['ch_base']))
        key=' '.join(f"ce_{k}={bits}'d{n};" for k,(bits,n) in use.items())
        top,count=re.subn(rf"4'd{lid}: begin ce_mode=.*?src_is_b=1'b[01]; end",
                           f"4'd{lid}: begin {key} src_is_b=1'b{int(lid%2==1 and lid!=11)}; end",top)
        check(count==1, 'Missing top schedule slot')
        prior='input' if lid==0 else f'L{lid-1:02}'
        args=[m['mode'],ih,iw,oh,ow,l['in_channels'],l['out_channels'],m['stride'],m['pad_top'],m['pad_left'],
              m['w_base'],m['g_base'],m['ch_base']]
        bench,count=re.subn(rf'run_conv_layer\(\s*{lid}, tid, [^\n]+',
            f'run_conv_layer({lid}, tid, "{prior}", "{l["id"]}", '+', '.join(map(str,args))+', stall_arg != 0);',bench)
        check(count==1,'Missing bench schedule slot')
    return {'tilecnn_top.sv':top,'tb_layers.sv':bench}


def main():
    gate=json.loads((BASE.parent/'s1/paired_test_shift.json').read_bytes())['small']
    check(gate['paired_delta_vs_base']>=-.02 and gate['paired_delta_ci95'][0]>-.05,'S1 trigger not satisfied')
    blob=(BASE.parent/'s1/seed_0/small/model_seed0_int8.tflite').read_bytes()
    golden,ref,layers,params=describe(blob,allow_small=True)
    spec=manifest(blob,layers,params)
    BASE.mkdir(exist_ok=False)
    def sink(path,data):
        out=BASE/path.relative_to(ROOT/'fpga/sim')
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_bytes(data)
    for name,(layer,bits) in params.items():
        sink(ROOT/'fpga/sim/vectors'/name,encode_mem(layer,bits))
    spec['vectors']=generate(blob,golden,ref,layers,0,86,sink)
    (BASE/'vectors/manifest.json').write_bytes(json_bytes(spec))
    (BASE/'layer_table.md').write_bytes(table(spec))
    rom=pack(BASE/'vectors',BASE/'out/roms_p8',8)
    sources=build_sources(spec,rom)
    paths={}
    for name,text in sources.items():
        path=BASE/name
        path.write_bytes(text.encode('utf-8'))
        paths[name]=sha(path.read_bytes())
    summary=dict(model_sha256=sha(blob),fixture_index_sha256=spec['vectors']['sha256'],
                 rtl_layer_bytes=sum(l['output_bytes'] for l in layers if l['op']!='RESHAPE'),
                 sources=paths)
    (BASE/'summary.json').write_bytes(json_bytes(summary))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
