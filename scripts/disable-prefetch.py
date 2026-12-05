"""Do not pre-fault tens of GB into an 8GB iPad at model load."""
from pathlib import Path
import sys
p = Path(sys.argv[1])
s = p.read_text()
before = 'ml.init_mappings(true, use_mlock ? &pimpl->mlock_mmaps : nullptr);'
after = 'ml.init_mappings(false, use_mlock ? &pimpl->mlock_mmaps : nullptr);'
if after not in s:
    if s.count(before) != 1:
        raise SystemExit('Pinned llama.cpp prefetch call changed; review required')
    p.write_text(s.replace(before, after))
