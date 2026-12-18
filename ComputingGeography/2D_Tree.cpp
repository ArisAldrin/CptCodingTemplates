#include <bits/stdc++.h>
using namespace std;
using pii = pair<int , int>;
const int INF = 1e18;
const int NIL = -INF;

template<typename T>
class KDTree2D{
    using ptt = pair<T , T>;

    class node{
    public:
        int ls , rs , sz;
        ptt pt , lr , ud;
        node() : ls(NIL) , rs(NIL) , sz(1) , pt({0 , 0}) , lr({0 , 0}) , ud({0 , 0}) {}
    };
    vector<node> tr;
    int rt;
    T eps = is_floating_point<T>::value ? static_cast<T>(EPS) : T(0);

    void pushup(int now){
        auto & p = tr[now];
        p.sz = 1;
        p.lr = {p.pt.fs , p.pt.fs};
        p.ud = {p.pt.sc , p.pt.sc};
        for(auto son : {p.ls , p.rs}){
            if(son == NIL) continue;
            p.sz += tr[son].sz;
            p.lr.fs = min(p.lr.fs , tr[son].lr.fs);
            p.lr.sc = max(p.lr.sc , tr[son].lr.sc);
            p.ud.fs = min(p.ud.fs , tr[son].ud.fs);
            p.ud.sc = max(p.ud.sc , tr[son].ud.sc);
        }
    }

    int build(int l , int r , int dim){
        if(l > r) return NIL;
        int md = l + r >> 1;
        nth_element(tr.begin() + l , tr.begin() + md , tr.begin() + r + 1 , [&](const node & A , const node & B){
            return dim == 0 ? A.pt.fs < B.pt.fs : A.pt.sc < B.pt.sc;
        });
        tr[md].ls = build(l , md - 1 , dim ^ 1);
        tr[md].rs = build(md + 1 , r , dim ^ 1);
        pushup(md);
        return md;
    }

    T dis2(const ptt & a , const ptt & b){
        T dx = a.fs - b.fs , dy = a.sc - b.sc;
        return dx * dx + dy * dy;
    }

    T mndis2rec(int u , const ptt & q){
        T dx = 0 , dy = 0;
        if(q.fs < tr[u].lr.fs) dx = tr[u].lr.fs - q.fs;
        else if(q.fs > tr[u].lr.sc) dx = q.fs - tr[u].lr.sc;
        if(q.sc < tr[u].ud.fs) dy = tr[u].ud.fs - q.sc;
        else if(q.sc > tr[u].ud.sc) dy = q.sc - tr[u].ud.sc;
        return dx * dx + dy * dy;
    }

    void askmin(int u , const ptt & q , T & res){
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

    int askrec(int u , const ptt & lr , const ptt & ud){
        if(u == NIL) return 0;
        if(tr[u].lr.sc - lr.fs < -eps || tr[u].lr.fs - lr.sc > eps || tr[u].ud.sc - ud.fs < -eps || tr[u].ud.fs - ud.sc > eps) return 0;
        if(tr[u].lr.fs - lr.fs >= -eps && tr[u].lr.sc - lr.sc <= eps && tr[u].ud.fs - ud.fs >= -eps && tr[u].ud.sc - ud.sc <= eps) return tr[u].sz;
        int res = 0;
        if(tr[u].pt.fs - lr.fs >= -eps && tr[u].pt.fs - lr.sc <= eps && tr[u].pt.sc - ud.fs >= -eps && tr[u].pt.sc - ud.sc <= eps) ++res;
        res += askrec(tr[u].ls , lr , ud);
        res += askrec(tr[u].rs , lr , ud);
        return res;
    }

public:
    KDTree2D(const vector<ptt> & a){ // a must be 0-indexed
        int n = a.size();
        tr.assign(n , node());
        for(int i = 0 ; i < n ; ++i) tr[i].pt = a[i];
        rt = build(0 , n - 1 , 0);
    }

    T qmin(const ptt & q){
        T res = INF;
        askmin(rt , q , res);
        return res;
    }

    int qrec(const ptt & lr , const ptt & ud){
        return askrec(rt , lr , ud);
    }
};