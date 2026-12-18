#include<bits/stdc++.h>
using namespace std;
using db = double;
const db EPS = 1e-10;

int sgn(db x){
    if(abs(x) < EPS) return 0;
    return x < 0 ? -1 : 1;
}

int cmp(db a , db b){
    return sgn(a - b);
}

class DB{
public:
    db v;
    DB(db _v = 0) : v(_v) {}

    friend bool operator==(const DB & a , const DB & b){ return cmp(a.v , b.v) == 0; }
    friend bool operator!=(const DB & a , const DB & b){ return cmp(a.v , b.v) != 0; }
    friend bool operator< (const DB & a , const DB & b){ return cmp(a.v , b.v) < 0; }
    friend bool operator> (const DB & a , const DB & b){ return cmp(a.v , b.v) > 0; }
    friend bool operator<=(const DB & a , const DB & b){ return cmp(a.v , b.v) <= 0; }
    friend bool operator>=(const DB & a , const DB & b){ return cmp(a.v , b.v) >= 0; }
};