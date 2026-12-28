from pathlib import Path
p=Path('scripts/variable.cpp').read_text()
p=p.replace('  for(int i=0;i<n;i++){\n    V diag=f[0].x,left=inf;\n    f[0].x=inf;', '''  std::vector<Vec> edge(n+1);
  edge[0].x=_mm512_setzero_pd();
  for(int i=1;i<=n;i++)edge[i].x=inf;
  constexpr int step=D==8?64:(D==15?32:192);
  for(int col=0;col<n;col+=step){
  V prev=edge[0].x;
  edge[0].x=inf;
  for(int i=0;i<n;i++){
    V diag=prev,left=edge[i+1].x;
    prev=left;''').replace('    for(int j=0;j<n;j++){','    for(int j=col;j<std::min(n,col+step);j++){').replace('  }\n  for(int l=0;l<8 &&','    edge[i+1].x=left;\n  }}\n  for(int l=0;l<8 &&')
Path('scripts/tile.cpp').write_text(p)
Path('scripts/tcpu.py').write_text(Path('scripts/vcpu.py').read_text().replace('variablecpu.so','tile.so'))
