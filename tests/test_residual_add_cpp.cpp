#include "residual_add.h"
#include <cassert>
int main() {
    float a[16]={1},b[16]={2},out[32]={0};
    assert(!residual_add(out,32,a,16,b,16,1,1,16));
    assert(out[0]==3);
}
