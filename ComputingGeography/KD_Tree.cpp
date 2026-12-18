#include "bits/stdc++.h"
using namespace std;
using pii = pair<int , int>;
const int INF = 1e18;
const int NIL = -INF;

template<typename T , int K>
class KDTree{
    using ptt = pair<T , T>;

    class node{
    public:
        int ls , rs , sz;
        array<T , K> pt;
        array<ptt , K> bd;
        node() : ls(NIL) , rs(NIL) , sz(1) {
            pt.fill(T(0));
            bd.fill({T(0) , T(0)});
        }
    };
    vector<node> tr;
    int rt;
    T eps = is_floating_point<T>::value ? static_cast<T>(EPS) : T(0);

    void pushup(int now){
        auto & p = tr[now];
        p.sz = 1;
        for(int i = 0 ; i < K ; ++i) p.bd[i] = {p.pt[i] , p.pt[i]};
        for(auto son : {p.ls , p.rs}){
            if(son == NIL) continue;
            p.sz += tr[son].sz;
            for(int i = 0 ; i < K ; ++i){
                p.bd[i].fs = min(p.bd[i].fs , tr[son].bd[i].fs);
                p.bd[i].sc = max(p.bd[i].sc , tr[son].bd[i].sc);
            }
        }
    }

    int build(int l , int r , int dim){
        if(l > r) return NIL;
        int md = l + r >> 1;
        nth_element(tr.begin() + l , tr.begin() + md , tr.begin() + r + 1 , [&](const node & A , const node & B){
            return A.pt[dim] < B.pt[dim];
        });
        int nxt = (dim + 1) % K;
        tr[md].ls = build(l , md - 1 , nxt);
        tr[md].rs = build(md + 1 , r , nxt);
        pushup(md);
        return md;
    }

    T dis2(const array<T , K> & a , const vector<T> & b){
        T res = 0;
        for(int i = 0 ; i < K ; ++i){
            T d = a[i] - b[i];
            res += d * d;
        }
        return res;
    }

    T mndis2rec(int u , const vector<T> & q){
        T res = 0;
        for(int i = 0 ; i < K ; ++i){
            T d = 0;
            if(q[i] < tr[u].bd[i].fs) d = tr[u].bd[i].fs - q[i];
            else if(q[i] > tr[u].bd[i].sc) d = q[i] - tr[u].bd[i].sc;
            res += d * d;
        }
        return res;
    }

    void askmin(int u , const vector<T> & q , T & res){
        if(u == NIL) return;
        res = min(res , dis2(tr[u].pt , q));
        T dl = tr[u].ls == NIL ? INF : mndis2rec(tr[u].ls , q);
        T dr = tr[u].rs == NIL ? INF : mndis2rec(tr[u].rs , q);
        if(dl < dr){
            if(dl < res) askmin(tr[u].ls , q , res);
            if(dr < res) askmin(tr[u].rs , q , res);
        }
        else{
            if(dr < res) askmin(tr[u].rs , q , res);
            if(dl < res) askmin(tr[u].ls , q , res);
        }
    }

    int askrec(int u , const vector<ptt> & rg){
        if(u == NIL) return 0;
        bool in = 1;
        for(int i = 0 ; i < K ; ++i){
            if(tr[u].bd[i].sc - rg[i].fs < -eps || tr[u].bd[i].fs - rg[i].sc > eps) return 0;
            if(tr[u].bd[i].fs - rg[i].fs < -eps || tr[u].bd[i].sc - rg[i].sc > eps) in = 0;
        }
        if(in) return tr[u].sz;
        int res = 1;
        for(int i = 0 ; i < K ; ++i){
            if(tr[u].pt[i] - rg[i].fs < -eps || tr[u].pt[i] - rg[i].sc > eps){
                res = 0;
                break;
            }
        }
        res += askrec(tr[u].ls , rg);
        res += askrec(tr[u].rs , rg);
        return res;
    }

public:
    KDTree(const vector<vector<T>> & a){
        int n = a.size();
        tr.assign(n , node());
        for(int i = 0 ; i < n ; ++i){
            for(int j = 0 ; j < K ; ++j) tr[i].pt[j] = a[i][j];
        }
        rt = build(0 , n - 1 , 0);
    }

    T qmin(const vector<T> & q){
        T res = INF;
        askmin(rt , q , res);
        return res;
    }

    int qrec(const vector<ptt> & rg){
        return askrec(rt , rg);
    }
};