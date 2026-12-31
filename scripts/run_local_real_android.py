"""R4-01 on a local Android emulator; install no private fixtures in APKs."""

import argparse
import hashlib
import json
import os
import subprocess
import uuid
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
R4=ROOT/'results/next_phase/r4'
PKG='et.edu.aau.exw'
LOC='files/r4_parity'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial', required=True)
    args=parser.parse_args()
    if not args.serial.startswith('emulator-'):
        raise ValueError('Private parity fixtures are authorized for the local emulator only')
    sdk=Path(os.environ['ANDROID_HOME'])
    name='adb.exe' if os.name=='nt' else 'adb'
    cmd=[str(sdk/'platform-tools'/name),'-s',args.serial]

    def adb(*args, data=None):
        return subprocess.run([*cmd,*args],input=data,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                              check=True,timeout=180).stdout

    summary=json.loads((R4/'summary.json').read_bytes())
    inputs=(R4/'out/golden/inputs.bin').read_bytes()
    logits=(R4/'out/golden/logits.bin').read_bytes()
    blob=(R4/'cb12.tflite').read_bytes()
    for data, expected in ((inputs,summary['packed_sha256']['inputs.bin']),
                           (logits,summary['packed_sha256']['logits.bin']), (blob,summary['model_sha256'])):
        assert hashlib.sha256(data).hexdigest()==expected
    apk=ROOT/'android/app/build/outputs/apk'
    for sub in ('debug/app-debug.apk','androidTest/debug/app-debug-androidTest.apk'):
        print(adb('install','-r',str(apk/sub)).decode().strip(),flush=True)
    staging='/data/local/tmp/exw-r4-'+uuid.uuid4().hex
    try:
        adb('shell',f'run-as {PKG} mkdir -p {LOC}')
        adb('shell','mkdir',staging)
        # adb sync is binary-safe on Windows as well; instrumentation checks both file digests.
        for source in (R4/'cb12.tflite', R4/'out/golden/inputs.bin'):
            temp=f'{staging}/{source.name}'
            adb('push',str(source),temp)
            adb('shell','chmod','644',temp)
            adb('shell','run-as',PKG,'cp',temp,f'{LOC}/{source.name}')
        adb('shell','rm','-rf',staging)
        log=adb('shell','am','instrument','-w','-r','-e','class',f'{PKG}.LocalRealParityTest',
                '-e','exw_local_real_parity','true','-e','input_sha',summary['packed_sha256']['inputs.bin'],
                f'{PKG}.test/androidx.test.runner.AndroidJUnitRunner').decode('utf-8',errors='replace')
        (R4/'android_instrumentation.log').write_text(log,encoding='utf-8')
        if 'OK (1 test)' not in log or 'FAILURES' in log:
            raise RuntimeError(log)
        got=adb('exec-out','run-as',PKG,'cat',f'{LOC}/android_logits.bin')
        a=np.frombuffer(got,dtype=np.int8).astype(int).reshape(512,3)
        b=np.frombuffer(logits,dtype=np.int8).astype(int).reshape(512,3)
        values,counts=np.unique(abs(a-b).max(axis=1),return_counts=True)
        result=dict(tiles=512,backend='Android INT8 optimized',max_tile_lsb_hist=dict(zip(values.tolist(),counts.tolist(),strict=True)),
                    exact_tiles=int(np.sum(np.all(a==b,axis=1))), disagreements=np.flatnonzero(a.argmax(1)!=b.argmax(1)).tolist(),
                    strict_exact_pass=bool(np.array_equal(a,b)))
        (R4/'android_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result,indent=2))
    finally:
        adb('shell',f'run-as {PKG} rm -rf {LOC}')
        adb('shell','rm','-rf',staging)


if __name__=='__main__':
    main()
