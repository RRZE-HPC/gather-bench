# Instruction counts inside the hot loop of each gather_ext.cc kernel, from an objdump -d -C listing.
# Usage: python3 asm_loopcheck.py gather_ext.dis
import re, sys
# per kernel: instruction counts inside the hottest (largest backward-branch) loop
fn=None; rows={}
for line in open(sys.argv[1]):
    m=re.match(r'^[0-9a-f]+ <(.*)>:$', line.strip())
    if m: fn=m.group(1); rows[fn]=[]; continue
    m=re.match(r'^\s*([0-9a-f]+):\s*(.*)$', line.rstrip())
    if m and fn: rows[fn].append((int(m.group(1),16), re.sub(r'\s+',' ',m.group(2))))
for fn, ins in sorted(rows.items()):
    if not re.search(r'k_(gfl|sc|chain)', fn): continue
    def work(lo,hi):
        return sum(1 for a,t in ins if lo<=a<=hi and re.match(r'(ld1[wd] |ld1sw|st1|ldr|vgather|vpgather|vscatter|vfmadd|fmla|vmovups)', t))
    best=None
    for a,t in ins:
        m=re.match(r'^(b\.\w+|b|cbnz|cbz|j\w+) .*?([0-9a-f]+) <', t)
        if m:
            tg=int(m.group(2),16)
            if tg<a:
                key=(work(tg,a), -(a-tg))
                if best is None or key>best[2]: best=(tg,a,key)
    if not best: continue
    body=[t for a,t in ins if best[0]<=a<=best[1]]
    c=dict(g=0,s=0,f=0,dl=0,cl=0,sp=0)
    for t in body:
        op=t.split()[0]
        vec_idx=re.search(r'\[x\d+, z\d+', t) or re.search(r'\(%\w+,%zmm\d+,\d\)', t) or re.search(r'\(%\w+,%ymm\d+,\d\)', t)
        if (op.startswith('ld1') or 'gather' in op) and vec_idx: c['g']+=1
        if (op.startswith('st1') or 'scatter' in op) and vec_idx: c['s']+=1
        if op.startswith(('vfmadd','fmla','fmad')): c['f']+=1
        if 'z31' in t and op in ('ldr','vmovups') or ('%zmm31' in t and op=='vmovups'): c['dl']+=1
        if (op.startswith(('ld1r','vbroadcast')) or (op.startswith('ld1') and re.search(r'\[x\d+\]$',t))) and not vec_idx: c['cl']+=1
        if '[sp' in t or '(%rsp)' in t: c['sp']+=1
    print(f"{fn[:48]:48s} loop_insns={len(body):4d} gather={c['g']:2d} scatter={c['s']:2d} fma={c['f']:3d} deadload={c['dl']:3d} const_reload={c['cl']:2d} stackrefs={c['sp']:2d}")
