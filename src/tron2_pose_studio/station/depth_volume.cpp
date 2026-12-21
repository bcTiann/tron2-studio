// CPU only. Input is rectified camera depth, capture-time calibration and robot
// geometry. No simulator objects, planner targets or commands enter the map.
#include <algorithm>
#include <cmath>
#include <cstdint>

struct P { float x, y, z; };
static inline P apply(const float* t, P p) {
    return {t[0]*p.x+t[1]*p.y+t[2]*p.z+t[3],
            t[4]*p.x+t[5]*p.y+t[6]*p.z+t[7],
            t[8]*p.x+t[9]*p.y+t[10]*p.z+t[11]};
}

// Render the front-most robot surface into the depth sensor frame. Sparse
// boundary pixels deliberately cannot establish high confidence by themselves.
extern "C" void render_body(int n, const P* samples, const float* t, const float* k,
                            int w, int h, float radius, float* out) {
    for (int i=0; i<n; ++i) {
        P p=apply(t,samples[i]);
        if (p.z<.035f || p.z>2) continue;
        float x=p.x*k[0]/p.z, y=p.y*k[4]/p.z;
        if (k[14]) {
            // Isaac's rgb and depth share Brown-Conrady lens distortion.
            float u=x/k[0], v=y/k[4], r=u*u+v*v;
            float s=1+r*(k[9]+r*(k[10]+r*k[13]));
            x=k[0]*(u*s+2*k[11]*u*v+k[12]*(r+2*u*u))-.5f;
            y=k[4]*(v*s+2*k[12]*u*v+k[11]*(r+2*v*v))-.5f;
        }
        int a=int(std::round(x+k[2])), b=int(std::round(y+k[5]));
        int r=std::min(7,int(radius*k[0]/p.z+.5f));
        if (a < -r || b < -r || a >= w+r || b >= h+r) continue;
        for (int j=std::max(0,b-r); j<=std::min(h-1,b+r); ++j)
            for (int l=std::max(0,a-r); l<=std::min(w-1,a+r); ++l) {
                float& d=out[j*w+l];
                if (!d || p.z<d) d=p.z;
            }
    }
}

struct Sample { P p; float q; uint8_t r,g,b,flag; int pixel; P measured; };
static_assert(sizeof(Sample)==36);
extern "C" int project_depth(int w,int h,const uint16_t* z,const uint16_t* raw,
    const P* rays,const float* t,const float* lens,const float* body,const uint8_t* rgb,
    int rw,int rh,float confidence, Sample* samples, uint16_t* visibility) {
    int n=0;
    for (int i=0;i<w*h;++i) {
        int d=z[i];
        if (d<35 || d>2000 || !raw[i]) continue;
        int x=i%w, y=i/w;
        float m=.001f*d;
        P a=rays[i], local={a.x*m,a.y*m,m};
        int u=x,v=y;
        float cz=m;
        if (lens[12]) {
            P c=apply(lens,local);
            if (c.z<.001f) continue;
            u=int(std::round(c.x*lens[13]/c.z+lens[15]));
            v=int(std::round(c.y*lens[14]/c.z+lens[16]));
            cz=c.z;
        }
        int pix=(u>=0 && v>=0 && u<rw && v<rh) ? v*rw+u : -1;
        if (pix>=0) {
            auto& front=visibility[pix];
            int mm=int(cz*1000+.5f);
            if (!front || front>mm) front=mm;
        }
        int support=0, model=0;
        float gap=body[i] ? std::abs(body[i]-m) : 99.f;
        const int tol=std::max(3,d/80);
        if (x && y && x+1<w && y+1<h) {
            for (int j : {i-1,i+1,i-w,i+w}) {
                support+=std::abs(int(z[j])-d)<=tol && z[j]>0;
                model+=body[j]>0 && std::abs(body[j]-body[i])<.003f;
            }
        }
        // Keep uncertain contacts. A depth discontinuity, a silhouette or
        // disagreement with the raw reading prevents a hard removal.
        int flag=gap<.012f ? 1 : 0;
        if (gap<.0015f && model==4 && support==4 && std::abs(int(raw[i])-d)<=1
            && std::abs(body[i]-.001f*raw[i])<.0015f) flag=2;
        float q=confidence*(.18f+support*.205f)/(m*(1+a.x*a.x+a.y*a.y));
        if (flag==1) q*=.32f;
        if (std::abs(int(raw[i])-d)>5) q*=.25f;
        const uint8_t gray[3]={115,130,145};
        const uint8_t* color=pix<0 ? gray : rgb+pix*3;
        float zraw=raw[i]*.001f;
        P measured=apply(t,{a.x*zraw,a.y*zraw,zraw});
        samples[n++]={apply(t,local),q,color[0],color[1],color[2],uint8_t(flag),i,measured};
    }
    // At a colour/depth baseline, a nearer surface may hide the colour
    // pixel of an otherwise valid range measurement. Do not paint it with
    // the foreground colour. Preserve the geometry for the profiles.
    if (lens[12] && std::abs(lens[3])>.001f) {
        for (int j=0;j<n;j++) {
            auto& a=samples[j];
            int i=a.pixel;
            P ray=rays[i]; float m=z[i]*.001f;
            P c=apply(lens,{ray.x*m,ray.y*m,m});
            if (c.z<.001f) continue;
            int u=int(std::round(c.x*lens[13]/c.z+lens[15]));
            int v=int(std::round(c.y*lens[14]/c.z+lens[16]));
            if (u>=0 && v>=0 && u<rw && v<rh && visibility[v*rw+u]+18<c.z*1000) {
                a.r=115; a.g=130; a.b=145; a.q*=.5f;
            }
        }
    }
    return n;
}

// Four slots per bucket. A very long sweep evicts oldest entries first.
// Coordinates in metres, millimetre voxels. A representative is always a
// measured sample, never a centroid in free space between two surfaces.
struct Cell {
    P p;
    float q;
    uint32_t time, frame;
    int source;
    uint8_t r,g,b,flag;
};
static_assert(sizeof(Cell)==32);
static inline uint32_t hash3(int x,int y,int z) {
    return uint32_t(x)*73856093u ^ uint32_t(y)*19349663u ^ uint32_t(z)*83492791u;
}
static inline int bin(float x) {return int(std::floor(x*1000.f));}
extern "C" void merge_depth(Cell* cells,uint32_t mask, const Sample* s,int n,int eye,
                            uint32_t now,uint32_t frame) {
    // Keep coincident returns separable for per-view camera selection.
    const uint32_t salt=uint32_t(eye)*2654435761u;
    for(int i=0;i<n;i++){
        if (i+16<n) {
            P f=s[i+16].p;
            __builtin_prefetch(cells+4*((hash3(bin(f.x),bin(f.y),bin(f.z))^salt)&mask),1,1);
        }
        auto& a=s[i];
        if (a.flag==2) continue;
        int x=bin(a.p.x),y=bin(a.p.y),z=bin(a.p.z);
        Cell* start=cells+4*((hash3(x,y,z)^salt)&mask), *dst=start;
        for(int j=0;j<4;j++) {
            Cell* c=start+j;
            if (!c->frame || ((c->source>>24)==eye && bin(c->p.x)==x && bin(c->p.y)==y && bin(c->p.z)==z)) {
                dst=c; break;
            }
            if (c->time<dst->time || (c->time==dst->time && c->q<dst->q)) dst=c;
        }
        if(dst->frame==frame && dst->q>=a.q) continue;
        *dst={a.p,a.q,now,frame,(eye<<24)|i,a.r,a.g,a.b,a.flag};
    }
}
struct Cloud { P p; P measured; uint8_t r,g,b,pad; };
static_assert(sizeof(Cloud)==28);
// 0.1 mm packing is finer than both voxel pitch and sensor quantisation.
struct Profile { int16_t x,y,z,alpha; uint8_t r,g,b,eye; uint16_t capture; };
static_assert(sizeof(Profile)==14);
static inline int16_t fixed(float x) { return int16_t(std::nearbyint(x*10000)); }
extern "C" void export_depth(const Cell* cells,int length,uint32_t now,uint32_t frame,
    const float* target,int cloudstep,Cloud* cloud,int maxcloud,Profile* profile,int* counts, const Sample* const* current,
    const uint32_t* latest) {
    int n=0,m=0;
    float co=target[3],si=target[4];
    for (int i=0;i<length;i++) {
        auto& a=cells[i];
        if (!a.frame || now-a.time>=2000) continue;
        float dx=a.p.x-target[0],dy=a.p.y-target[1],dz=a.p.z-target[2];
        float fade=std::min(1.f,(2000-(now-a.time))/1500.f);
        if (a.flag) fade*=.29f;
        // Preserve the target strips at full resolution. Also send the local
        // columns around the target and the measured hand (including off-axis
        // points). Each cell is emitted only once, even where columns overlap.
        float hx=a.p.x-target[5],hy=a.p.y-target[6];
        bool strip=dz<.26f && dx*dx+dy*dy<.25f &&
            (std::abs(dx*co+dy*si)<.018f || std::abs(dy*co-dx*si)<.018f);
        bool nearby=dx*dx+dy*dy<.19f*.19f || hx*hx+hy*hy<.19f*.19f;
        if (strip || nearby) {
            // Negative weight marks history for the precise slice only.
            int16_t weight=fixed(fade*std::min(1.f,.5f+a.q*.42f));
            // Cameras arrive independently. Allow a brief gap, without
            // refreshing old captures or making them pickable in 3-D.
            uint8_t eye=uint8_t(a.source>>24);
            if (a.frame!=latest[eye] || now-a.time>150) weight=-weight;
            profile[n++]={fixed(a.p.x),fixed(a.p.y),fixed(a.p.z),weight,
                          a.r,a.g,a.b,eye,uint16_t(a.frame)};
        }
        if (!cloudstep || m>=maxcloud) continue;
        // Stable display-only thinning, independent of profile resolution.
        int density=cloudstep*(dx*dx+dy*dy+dz*dz<.0225f ? 1 : 4);
        if (density>1 && (hash3(bin(a.p.z),bin(a.p.x),bin(a.p.y))%density)) continue;
        float l=.18f+.82f*fade;
        P measured={NAN,NAN,NAN};
        if (a.frame==frame && !a.flag && current[a.source>>24]) {
            P raw=current[a.source>>24][a.source&0xffffff].measured;
            float x=raw.x-a.p.x,y=raw.y-a.p.y,z=raw.z-a.p.z;
            if (x*x+y*y+z*z<=.006f*.006f) measured=raw;
        }
        cloud[m++]={a.p,measured,
                    uint8_t(l*a.r),uint8_t(l*a.g),uint8_t(l*a.b),0};
    }
    counts[0]=n; counts[1]=m;
}
