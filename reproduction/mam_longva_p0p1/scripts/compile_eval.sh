set -eu
source "$(dirname "$0")/env.sh"
src=$R/mam_reactor_rebuttal/session_gt8
sed -e 's/int packed) {/int packed,int nq) {/' -e 's/10\*nr/nq*nr/g' "$src/diagonal.cu" >scripts/variable.cu
sed -e 's/diagonal.so/variable.so/g' -e 's/+\[ct.c_int\]$/+[ct.c_int]*2/' -e 's/p.shape\[0\]==10/0<p.shape[0]<=100/' -e 's/3,10,r/3,len(p),r/' -e 's/empty(10,r/empty(len(p),r/' -e 's/int(packed))/int(packed),len(p))/' -e '/^if __name__/,$d' "$src/dtw_exact.py" >scripts/vgpu.py
sed -e 's/int packed,int nt)/int packed,int nt,int nq)/' -e 's/30\*blocks/3*nq*blocks/g;s/%10/%nq/g;s/10\*blocks/nq*blocks/g;s/10\*g/nq*g/g' "$R/reproduction/TEST1250_all_session/cpu.cpp" > scripts/variable.cpp
sed -e 's/libdtw.so/variablecpu.so/' -e 's/\];fn.restype/,c.c_int];fn.restype/' -e 's/==(10,/==(len(p),/' -e 's/(3,10,/(3,len(p),/' -e 's/40)))/40)),len(p))/' "$R/reproduction/TEST1250_all_session/cpu.py" > scripts/vcpu.py
g++ -march=native -O3 -ffp-contract=off -fopenmp -fPIC -shared scripts/variable.cpp -o scripts/variablecpu.so
/usr/local/cuda/bin/nvcc -arch=sm_86 -O3 --shared -Xcompiler -fPIC scripts/variable.cu -o scripts/variable.so
